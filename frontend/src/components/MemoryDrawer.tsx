import { type FormEvent, useCallback, useEffect, useRef, useState } from "react";
import {
  BrainCircuit,
  Check,
  Edit3,
  LoaderCircle,
  Plus,
  Trash2,
  X,
} from "lucide-react";
import { api, type MemoryListResponse, type MemoryRecord, type WorkbenchSettings } from "../api";
import { shortTime } from "./Sidebar";

type MemoryDrawerProps = {
  open: boolean;
  workspaceId: string | null;
  workspaceName: string;
  onClose: () => void;
  onNotify: (message: string) => void;
};

export default function MemoryDrawer({
  open,
  workspaceId,
  workspaceName,
  onClose,
  onNotify,
}: MemoryDrawerProps) {
  const [loading, setLoading] = useState(false);
  const [available, setAvailable] = useState(true);
  const [autoExtract, setAutoExtract] = useState(true);
  const [items, setItems] = useState<MemoryRecord[]>([]);
  const [newContent, setNewContent] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [editingId, setEditingId] = useState<number | null>(null);
  const [editingText, setEditingText] = useState("");

  const onNotifyRef = useRef(onNotify);
  onNotifyRef.current = onNotify;

  const loadMemories = useCallback(
    async (silent = false) => {
      if (!workspaceId) return;
      if (!silent) setLoading(true);
      try {
        const res = await api<MemoryListResponse>(`/workspaces/${workspaceId}/memories`);
        setItems(res.items);
        setAvailable(res.available);
        setAutoExtract(res.auto_extract_memory);
      } catch (error) {
        onNotifyRef.current(
          error instanceof Error ? error.message : "无法读取长期记忆列表。",
        );
      } finally {
        if (!silent) setLoading(false);
      }
    },
    [workspaceId],
  );

  useEffect(() => {
    if (open && workspaceId) {
      void loadMemories(false);
    }
  }, [open, workspaceId, loadMemories]);

  if (!open) return null;

  async function toggleAutoExtract(nextValue: boolean) {
    setAutoExtract(nextValue);
    try {
      const updated = await api<WorkbenchSettings>("/settings", {
        method: "PUT",
        body: JSON.stringify({ auto_extract_memory: nextValue }),
      });
      setAutoExtract(updated.auto_extract_memory);
      onNotify(
        updated.auto_extract_memory
          ? "已开启对话自动提取长期记忆。"
          : "已关闭自动提取；已有记忆仍参与检索且支持手动维护。",
      );
    } catch (error) {
      setAutoExtract(!nextValue);
      onNotify(error instanceof Error ? error.message : "无法更新自动提取设置。");
    }
  }

  async function handleCreate(event: FormEvent) {
    event.preventDefault();
    const clean = newContent.trim();
    if (!clean || !workspaceId || submitting) return;
    setSubmitting(true);
    try {
      await api<MemoryRecord>(`/workspaces/${workspaceId}/memories`, {
        method: "POST",
        body: JSON.stringify({ content: clean }),
      });
      setNewContent("");
      await loadMemories();
      onNotify("已保存项目长期记忆。");
    } catch (error) {
      onNotify(error instanceof Error ? error.message : "新增长期记忆失败。");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleSaveEdit(memoryId: number) {
    const clean = editingText.trim();
    if (!clean || !workspaceId || submitting) return;
    setSubmitting(true);
    try {
      await api<MemoryRecord>(`/workspaces/${workspaceId}/memories/${memoryId}`, {
        method: "PUT",
        body: JSON.stringify({ content: clean }),
      });
      setEditingId(null);
      setEditingText("");
      await loadMemories();
      onNotify("已更新该条记忆并重新计算语义向量。");
    } catch (error) {
      onNotify(error instanceof Error ? error.message : "修改长期记忆失败。");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleDelete(memoryId: number) {
    if (!workspaceId || submitting) return;
    setSubmitting(true);
    try {
      await api<void>(`/workspaces/${workspaceId}/memories/${memoryId}`, {
        method: "DELETE",
      });
      setItems((prev) => prev.filter((item) => item.id !== memoryId));
      onNotify("已移除该条长期记忆。");
    } catch (error) {
      onNotify(error instanceof Error ? error.message : "删除长期记忆失败。");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="drawer-overlay" role="dialog" aria-modal="true" aria-label="项目长期记忆管理">
      <div className="drawer-scrim" onClick={onClose} />
      <div className="drawer-panel">
        <div className="drawer-header">
          <div className="drawer-title-group">
            <BrainCircuit size={20} />
            <div>
              <h2>项目长期记忆（L3 偏好层）</h2>
              <small>作用域：{workspaceName || "未选择项目"} · 与认知掌握账本正交隔离</small>
            </div>
          </div>
          <button type="button" className="icon-button" onClick={onClose} aria-label="关闭抽屉">
            <X size={18} />
          </button>
        </div>

        <div className="drawer-body">
          <div className="setting-toggle-card">
            <div>
              <b>自动从对话中提取长期记忆</b>
              <p>
                默认开启。关闭后将停止在每轮对话末尾自动写入新记忆，但已有记忆仍会按语义检索并可手动增删改。
              </p>
            </div>
            <label className="switch-control">
              <input
                type="checkbox"
                checked={autoExtract}
                onChange={(event) => void toggleAutoExtract(event.target.checked)}
              />
              <span className="switch-slider" />
            </label>
          </div>

          <form className="memory-add-form" onSubmit={(event) => void handleCreate(event)}>
            <input
              value={newContent}
              onChange={(event) => setNewContent(event.target.value)}
              placeholder="手动记录你的背景偏好（如：熟悉 Python 异步，希望重点对比状态边界）…"
              maxLength={500}
              disabled={!available || submitting}
            />
            <button
              type="submit"
              className="primary-button"
              disabled={!available || !newContent.trim() || submitting}
            >
              <Plus size={15} /> 新增
            </button>
          </form>

          {!available && (
            <div className="drawer-warn-note">
              当前运行实例未挂载本地 Embedding 存储，仅可调整自动提取开关。
            </div>
          )}

          {loading ? (
            <div className="drawer-loading">
              <LoaderCircle className="spin" size={18} /> 正在读取项目长期记忆…
            </div>
          ) : items.length === 0 ? (
            <div className="drawer-empty">
              当前项目下暂无持久化记忆。你可以在上方手动添加学习背景或偏好。
            </div>
          ) : (
            <div className="memory-manage-list">
              {items.map((record) => {
                const isEditing = editingId === record.id;
                return (
                  <div className="memory-manage-item" key={record.id}>
                    {isEditing ? (
                      <div className="memory-edit-box">
                        <textarea
                          rows={2}
                          value={editingText}
                          onChange={(event) => setEditingText(event.target.value)}
                          maxLength={500}
                        />
                        <div className="memory-edit-actions">
                          <button
                            type="button"
                            className="primary-button btn-sm"
                            onClick={() => void handleSaveEdit(record.id)}
                            disabled={submitting || !editingText.trim()}
                          >
                            <Check size={14} /> 保存纠错
                          </button>
                          <button
                            type="button"
                            className="quiet-button"
                            onClick={() => {
                              setEditingId(null);
                              setEditingText("");
                            }}
                          >
                            取消
                          </button>
                        </div>
                      </div>
                    ) : (
                      <>
                        <p className="memory-manage-text">{record.content}</p>
                        <div className="memory-manage-meta">
                          <span className="memory-source-badge">
                            {record.source_thread_id === "manual" ? "手动录入" : "对话提取"}
                          </span>
                          <span>更新于 {shortTime(record.updated_at)}</span>
                          <div className="memory-item-btns">
                            <button
                              type="button"
                              className="quiet-button"
                              onClick={() => {
                                setEditingId(record.id);
                                setEditingText(record.content);
                              }}
                              disabled={submitting}
                            >
                              <Edit3 size={13} /> 纠错
                            </button>
                            <button
                              type="button"
                              className="quiet-button quiet-button-danger"
                              onClick={() => void handleDelete(record.id)}
                              disabled={submitting}
                            >
                              <Trash2 size={13} /> 删除
                            </button>
                          </div>
                        </div>
                      </>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
