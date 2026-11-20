# 文件用途：验证 Web API 的本地访问、工作区、会话和流式运行。
"""Behavior tests for local-only access, workspaces, and graph streaming."""

from __future__ import annotations

import tempfile
import unittest
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, TypedDict

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from web_app import _repeat_message_checkpoint, create_app


class FakeGraph:
    def __init__(self):
        self.contexts = []
        self.states = {}
        self.history = {}
        self.snapshot_states = {}
        self.run_calls = []
        self.deleted_threads = []
        self.checkpointer = self

    async def astream(self, input, *, config, context, stream_mode):
        thread_id = config["configurable"]["thread_id"]
        checkpoint_id = config["configurable"].get("checkpoint_id")
        self.contexts.append(
            {
                "thread_id": thread_id,
                "user_id": context["user_id"],
                "workspace_id": context.get("workspace_id"),
                "workspace_name": context.get("workspace_name"),
                "project_root": context.get("project_root"),
            }
        )
        message = input["messages"][0]
        user_text = message.get("content", "") if isinstance(message, dict) else message.content
        self.run_calls.append({"message": user_text, "checkpoint_id": checkpoint_id})
        yield {"retrieve_memory": {"retrieved_memories": [], "steps": ["retrieve_memory"]}}
        answer = f"来自 {context['user_id']} 的回答"
        prior_state = self.snapshot_states.get(checkpoint_id) if checkpoint_id else None
        prior_messages = (
            prior_state.get("messages", [])
            if prior_state is not None
            else self.states.get(thread_id, {}).get("messages", [])
        )
        self.states[thread_id] = {
            "messages": [*prior_messages, HumanMessage(user_text), AIMessage(answer)],
            "answer": answer,
            "steps": ["retrieve_memory", "analyze"],
        }
        yield {"analyze": {"answer": answer, "steps": ["retrieve_memory", "analyze"]}}

    async def aget_state(self, config):
        return SimpleNamespace(values=self.states.get(config["configurable"]["thread_id"], {}))

    async def aget_state_history(self, config, *, limit=None):
        thread_id = config["configurable"]["thread_id"]
        for snapshot in self.history.get(thread_id, [])[:limit]:
            yield snapshot

    async def adelete_thread(self, thread_id):
        self.deleted_threads.append(thread_id)
        self.states.pop(thread_id, None)
        self.history.pop(thread_id, None)


class WebAppTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.graph = FakeGraph()
        self.graph_workspaces = []
        self.project_a = Path(self.temp_dir.name) / "project-a"
        self.project_b = Path(self.temp_dir.name) / "project-b"
        self.project_a.mkdir()
        self.project_b.mkdir()
        self.same_name_a = Path(self.temp_dir.name) / "owner-a" / "shared"
        self.same_name_b = Path(self.temp_dir.name) / "owner-b" / "shared"
        self.same_name_a.mkdir(parents=True)
        self.same_name_b.mkdir(parents=True)
        self.picked_paths = iter([self.project_a, self.project_b])

        @asynccontextmanager
        async def runtime_factory():
            async def graph_for_workspace(workspace):
                self.graph_workspaces.append(workspace["workspace_id"])
                return self.graph

            yield {
                "graph": self.graph,
                "graph_for_workspace": graph_for_workspace,
                "memory_store": None,
            }

        self.app = create_app(
            data_dir=Path(self.temp_dir.name),
            runtime_factory=runtime_factory,
            directory_picker=lambda: next(self.picked_paths, None),
        )
        self.client = self.local_client(self.app)
        self.client.__enter__()

    @staticmethod
    def local_client(app):
        return TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000))

    def open_project(self):
        response = self.client.post("/api/workspaces/select")
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def tearDown(self):
        self.client.close()
        self.temp_dir.cleanup()

    def test_stream_uses_stable_local_profile_and_persists_visible_history(self):
        self.open_project()
        thread = self.client.post("/api/threads", json={"title": "新会话"}).json()
        response = self.client.post(
            f"/api/threads/{thread['id']}/runs",
            json={"message": "帮我看看项目"},
        )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("event: node_update", response.text)
        self.assertIn('"answer":"来自 ', response.text)
        self.assertIn("event: done", response.text)
        self.assertEqual(self.graph.contexts[0]["thread_id"], thread["id"])
        local_id = self.graph.contexts[0]["user_id"]
        self.assertTrue(local_id)
        with self.local_client(self.app) as reopened:
            self.assertEqual(reopened.get("/api/workspaces").json()["active_workspace_id"], thread["workspace_id"])
            history = reopened.get(f"/api/threads/{thread['id']}").json()
            self.assertEqual(history["messages"][-1], {"role": "assistant", "content": f"来自 {local_id} 的回答"})
            continued = reopened.post(f"/api/threads/{thread['id']}/runs", json={"message": "继续"})
            self.assertIn("event: done", continued.text)
        self.assertEqual(self.graph.contexts[-1]["user_id"], local_id)

    def test_repeat_run_branches_before_selected_prompt_and_discards_later_turns(self):
        self.open_project()
        thread = self.client.post("/api/threads", json={"title": "重跑测试"}).json()
        thread_id = thread["id"]
        prefix = [HumanMessage("第一问"), AIMessage("第一问的回答")]
        target = HumanMessage("重复这次提问")
        old_answer = AIMessage("旧回答")
        later_prompt = HumanMessage("后续提问")
        later_answer = AIMessage("后续回答")
        full_state = [*prefix, target, old_answer, later_prompt, later_answer]
        prior_config = {"configurable": {"thread_id": thread_id, "checkpoint_id": "before-repeat"}}
        self.graph.states[thread_id] = {"messages": full_state}
        self.graph.snapshot_states["before-repeat"] = {"messages": prefix}
        self.graph.history[thread_id] = [
            SimpleNamespace(config={"configurable": {"thread_id": thread_id, "checkpoint_id": "latest"}}, values={"messages": full_state}),
            SimpleNamespace(config=prior_config, values={"messages": prefix}),
        ]

        response = self.client.post(
            f"/api/threads/{thread_id}/runs",
            json={"message": "重复这次提问", "repeat_message_index": 2},
        )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.graph.run_calls[-1], {"message": "重复这次提问", "checkpoint_id": "before-repeat"})
        history = self.client.get(f"/api/threads/{thread_id}").json()["messages"]
        self.assertEqual(
            history,
            [
                {"role": "user", "content": "第一问"},
                {"role": "assistant", "content": "第一问的回答"},
                {"role": "user", "content": "重复这次提问"},
                {"role": "assistant", "content": f"来自 {self.graph.contexts[-1]['user_id']} 的回答"},
            ],
        )

    def test_repeat_run_rejects_stale_message_content(self):
        self.open_project()
        thread = self.client.post("/api/threads", json={"title": "重跑内容校验"}).json()
        thread_id = thread["id"]
        messages = [HumanMessage("当前提问"), AIMessage("回答")]
        self.graph.states[thread_id] = {"messages": messages}
        self.graph.history[thread_id] = [
            SimpleNamespace(config={"configurable": {"thread_id": thread_id}}, values={"messages": []})
        ]

        response = self.client.post(
            f"/api/threads/{thread_id}/runs",
            json={"message": "过期页面上的另一条提问", "repeat_message_index": 0},
        )

        self.assertIn("会话内容已变化", response.text)
        self.assertEqual(self.graph.run_calls, [])

    def test_repeat_checkpoint_forks_real_langgraph_before_selected_turn(self):
        class State(TypedDict, total=False):
            messages: Annotated[list[AnyMessage], add_messages]

        def answer(state):
            prompt = next(message.content for message in reversed(state["messages"]) if isinstance(message, HumanMessage))
            return {"messages": [AIMessage(content=f"回答：{prompt}")]}

        async def exercise():
            database = Path(self.temp_dir.name) / "repeat-checkpoints.sqlite"
            async with AsyncSqliteSaver.from_conn_string(str(database)) as saver:
                builder = StateGraph(State)
                builder.add_node("answer", answer)
                builder.add_edge(START, "answer")
                builder.add_edge("answer", END)
                graph = builder.compile(checkpointer=saver)
                config = {"configurable": {"thread_id": "repeat-real-checkpoint"}}
                await graph.ainvoke({"messages": [HumanMessage("第一问")]}, config)
                await graph.ainvoke({"messages": [HumanMessage("重跑目标") ]}, config)
                await graph.ainvoke({"messages": [HumanMessage("后续提问")]}, config)

                prompt, branch_config = await _repeat_message_checkpoint(graph, config, 2)
                await graph.ainvoke({"messages": [HumanMessage(prompt)]}, branch_config)
                current = await graph.aget_state(config)
                visible = [
                    ("user" if isinstance(message, HumanMessage) else "assistant", message.content)
                    for message in current.values["messages"]
                    if isinstance(message, (HumanMessage, AIMessage))
                ]

            self.assertEqual(
                visible,
                [
                    ("user", "第一问"),
                    ("assistant", "回答：第一问"),
                    ("user", "重跑目标"),
                    ("assistant", "回答：重跑目标"),
                ],
            )

        asyncio.run(exercise())

    def test_repeat_run_rejects_assistant_message_index_without_running_graph(self):
        self.open_project()
        thread = self.client.post("/api/threads", json={"title": "重跑索引校验"}).json()
        thread_id = thread["id"]
        messages = [HumanMessage("问题"), AIMessage("回答")]
        self.graph.states[thread_id] = {"messages": messages}
        self.graph.history[thread_id] = [
            SimpleNamespace(config={"configurable": {"thread_id": thread_id}}, values={"messages": []})
        ]

        response = self.client.post(
            f"/api/threads/{thread_id}/runs",
            json={"message": "回答", "repeat_message_index": 1},
        )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("event: error", response.text)
        self.assertIn("提问已不在当前会话中", response.text)
        self.assertEqual(self.graph.run_calls, [])

    def test_deleting_a_thread_removes_its_checkpoint_and_registry_record(self):
        self.open_project()
        thread = self.client.post("/api/threads", json={"title": "待删除会话"}).json()

        response = self.client.delete(f"/api/threads/{thread['id']}")

        self.assertEqual(response.status_code, 204)
        self.assertEqual(self.graph.deleted_threads, [thread["id"]])
        self.assertEqual(self.client.get(f"/api/threads/{thread['id']}").status_code, 404)

    def test_workspace_selection_uses_native_picker_and_binds_new_threads(self):
        response = self.client.post(
            "/api/workspaces/select",
            json={"path": "C:/must-not-be-trusted"},
        )
        self.assertEqual(response.status_code, 201, response.text)
        workspace_a = response.json()
        self.assertEqual(Path(workspace_a["canonical_path"]), self.project_a.resolve())
        self.assertEqual(workspace_a["display_name"], "project-a")

        thread = self.client.post("/api/threads", json={"title": "绑定项目"}).json()
        self.assertEqual(thread["workspace_id"], workspace_a["workspace_id"])
        self.assertEqual(thread["workspace_name"], "project-a")

        second = self.client.post("/api/workspaces/select")
        self.assertEqual(second.status_code, 201, second.text)
        workspace_b = second.json()
        run = self.client.post(
            f"/api/threads/{thread['id']}/runs",
            json={"message": "检查原项目", "workspace_id": workspace_b["workspace_id"]},
        )
        self.assertEqual(run.status_code, 200, run.text)
        self.assertEqual(self.graph.contexts[-1]["workspace_id"], workspace_a["workspace_id"])
        self.assertEqual(self.graph.contexts[-1]["workspace_name"], "project-a")
        self.assertEqual(Path(self.graph.contexts[-1]["project_root"]), self.project_a.resolve())
        self.assertEqual(self.graph_workspaces[-1], workspace_a["workspace_id"])
        new_thread = self.client.post("/api/threads", json={"title": "新项目会话"}).json()
        self.assertEqual(new_thread["workspace_id"], workspace_b["workspace_id"])
        history = self.client.get(f"/api/threads/{thread['id']}").json()
        self.assertEqual(history["workspace_id"], workspace_a["workspace_id"])

    def test_same_name_workspaces_stay_distinct_by_path(self):
        self.picked_paths = iter([self.same_name_a, self.same_name_b, self.same_name_a])
        first = self.open_project()
        second = self.open_project()
        reopened = self.open_project()
        self.assertEqual(first["display_name"], second["display_name"])
        self.assertNotEqual(first["workspace_id"], second["workspace_id"])
        self.assertEqual(reopened["workspace_id"], first["workspace_id"])
        self.assertEqual(len(self.client.get("/api/workspaces").json()["items"]), 2)

    def test_workspace_in_use_cannot_be_deleted_and_directory_is_revalidated(self):
        workspace = self.client.post("/api/workspaces/select").json()
        thread = self.client.post("/api/threads", json={"title": "固定项目"}).json()
        self.assertEqual(
            self.client.delete(f"/api/workspaces/{workspace['workspace_id']}").status_code,
            409,
        )
        self.project_a.rmdir()
        history = self.client.get(f"/api/threads/{thread['id']}")
        self.assertEqual(history.status_code, 409)
        run = self.client.post(
            f"/api/threads/{thread['id']}/runs", json={"message": "目录不存在"}
        )
        self.assertEqual(run.status_code, 409)

    def test_deleting_an_unused_active_workspace_selects_the_previous_project(self):
        first = self.open_project()["workspace_id"]
        self.picked_paths = iter([self.project_b])
        second = self.client.post("/api/workspaces/select").json()
        self.assertEqual(second["thread_count"], 0)
        self.assertEqual(
            self.client.delete(f"/api/workspaces/{second['workspace_id']}").status_code,
            204,
        )
        state = self.client.get("/api/workspaces").json()
        self.assertEqual(state["active_workspace_id"], first)
        activated = self.client.put(f"/api/workspaces/{first}/active")
        self.assertEqual(activated.status_code, 200, activated.text)
        self.assertEqual(activated.json()["workspace_id"], first)
        self.assertEqual(self.client.put("/api/workspaces/unknown/active").status_code, 404)
        self.assertEqual(self.client.delete(f"/api/workspaces/{first}").status_code, 204)
        self.assertEqual(self.client.get("/api/workspaces").json(), {"items": [], "active_workspace_id": None})

    def test_local_api_rejects_non_loopback_host_client_and_origin(self):
        with TestClient(self.app, base_url="http://127.0.0.1:8000", client=("192.0.2.1", 50000)) as remote:
            self.assertEqual(remote.get("/api/workspaces").status_code, 403)
        self.assertEqual(self.client.get("/api/threads", headers={"host": "untrusted.example"}).status_code, 403)
        response = self.client.post("/api/workspaces/select", headers={"origin": "https://untrusted.example"})
        self.assertEqual(response.status_code, 403)
        response = self.client.post("/api/workspaces/select", headers={"origin": "http://127.0.0.1:8000"})
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(response.json()["display_name"], "project-a")

    def test_fresh_workbench_opens_without_credentials_and_prompts_for_project(self):
        workspaces = self.client.get("/api/workspaces")
        self.assertEqual(workspaces.status_code, 200, workspaces.text)
        self.assertEqual(workspaces.json(), {"items": [], "active_workspace_id": None})
        self.assertEqual(self.client.get("/api/threads").json(), [])
        self.assertEqual(self.client.post("/api/threads", json={}).status_code, 409)

        selected = self.client.post("/api/workspaces/select")
        self.assertEqual(selected.status_code, 201, selected.text)
        created = self.client.post("/api/threads", json={"title": "本地对话"})
        self.assertEqual(created.status_code, 201, created.text)
        self.assertEqual(created.json()["workspace_id"], selected.json()["workspace_id"])
        self.assertFalse(self.client.cookies)
        self.assertEqual(self.client.get("/api/auth/me").status_code, 404)
        self.assertIn(self.client.post("/api/auth/login", json={}).status_code, (404, 405))



if __name__ == "__main__":
    unittest.main()
