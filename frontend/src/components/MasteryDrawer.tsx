import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Award,
  CheckCircle2,
  Code2,
  LoaderCircle,
  RotateCcw,
  X,
} from "lucide-react";
import { api, type MasteryListResponse, type MasteryRecord } from "../api";
import type { ExternalCodeFocus } from "./EvidenceInspector";
import { shortTime } from "./Sidebar";

type MasteryDrawerProps = {
  open: boolean;
  workspaceId: string | null;
  workspaceName: string;
  onClose: () => void;
  onFocusCode: (focus: ExternalCodeFocus) => void;
  onSummaryChange?: (weakCount: number, records: MasteryRecord[]) => void;
  onNotify: (message: string) => void;
};

export default function MasteryDrawer({
  open,
  workspaceId,
  workspaceName,
  onClose,
  onFocusCode,
  onSummaryChange,
  onNotify,
}: MasteryDrawerProps) {
  const [loading, setLoading] = useState(false);
  const [records, setRecords] = useState<MasteryRecord[]>([]);
  const [updatingId, setUpdatingId] = useState<string | null>(null);

  const onSummaryChangeRef = useRef(onSummaryChange);
  onSummaryChangeRef.current = onSummaryChange;
  const onNotifyRef = useRef(onNotify);
  onNotifyRef.current = onNotify;

  const loadMastery = useCallback(
    async (silent = false) => {
      if (!workspaceId) return;
      if (!silent) setLoading(true);
      try {
        const res = await api<MasteryListResponse>(`/workspaces/${workspaceId}/mastery`);
        setRecords(res.items);
        onSummaryChangeRef.current?.(res.weak_count, res.items);
      } catch (error) {
        onNotifyRef.current(
          error instanceof Error ? error.message : "读取项目掌握账本失败。",
        );
      } finally {
        if (!silent) setLoading(false);
      }
    },
    [workspaceId],
  );

  useEffect(() => {
    if (open && workspaceId) {
      void loadMastery(false);
    }
  }, [open, workspaceId, loadMastery]);

  if (!open) return null;

  async function handleOverride(record: MasteryRecord, nextStatus: "mastered" | "needs_review") {
    if (!workspaceId || updatingId) return;
    setUpdatingId(record.record_id);
    try {
      await api<MasteryRecord>(`/workspaces/${workspaceId}/mastery/${record.record_id}`, {
        method: "PUT",
        body: JSON.stringify({
          status: nextStatus,
          override_note:
            nextStatus === "mastered" ? "用户核对源码后手动确认为已掌握" : "用户手动标记需重新复习",
        }),
      });
      await loadMastery(true);
      onNotifyRef.current(
        nextStatus === "mastered"
          ? `已将「${record.title}」手动纠错为已掌握。`
          : `已将「${record.title}」标记为待复习。`,
      );
    } catch (error) {
      onNotifyRef.current(error instanceof Error ? error.message : "手动更新掌握状态失败。");
    } finally {
      setUpdatingId(null);
    }
  }

  return (
    <div className="drawer-overlay" role="dialog" aria-modal="true" aria-label="项目认知掌握账本">
      <div className="drawer-scrim" onClick={onClose} />
      <div className="drawer-panel">
        <div className="drawer-header">
          <div className="drawer-title-group">
            <Award size={20} />
            <div>
              <h2>项目掌握账本（L4 结构化认知层）</h2>
              <small>
                作用域：{workspaceName || "未选择项目"} · 绑定源码哈希防漂移 · 支持手动覆盖纠错
              </small>
            </div>
          </div>
          <button type="button" className="icon-button" onClick={onClose} aria-label="关闭掌握账本">
            <X size={18} />
          </button>
        </div>

        <div className="drawer-body">
          {loading ? (
            <div className="drawer-loading">
              <LoaderCircle className="spin" size={18} /> 正在核对掌握记录与源码锚点哈希…
            </div>
          ) : records.length === 0 ? (
            <div className="drawer-empty">
              当前项目尚未生成掌握记录。进入「引导学习」完成任意一步理解检验，或完成「面试演练」后，判断依据会自动沉淀于此。
            </div>
          ) : (
            <div className="mastery-record-list">
              {records.map((rec) => {
                const isDrifted = rec.effective_status === "drifted_review" || rec.drifted;
                const isMastered = rec.effective_status === "mastered";
                return (
                  <div
                    key={rec.record_id}
                    className={`mastery-card ${isDrifted ? "mastery-card-drifted" : isMastered ? "mastery-card-good" : "mastery-card-weak"}`}
                  >
                    <div className="mastery-card-top">
                      <div>
                        <b>{rec.title}</b>
                        <div className="mastery-code-ref">
                          <code>
                            {rec.path}:L{rec.start_line}–L{rec.end_line}
                          </code>
                          {rec.symbol && <span>{rec.symbol}</span>}
                        </div>
                      </div>
                      <span
                        className={`mastery-status-pill ${isDrifted ? "warn" : isMastered ? "good" : "weak"}`}
                      >
                        {isDrifted
                          ? "源码已变更·待复核"
                          : isMastered
                            ? `已掌握 (${rec.score}/5)`
                            : `待巩固 (${rec.score}/5)`}
                      </span>
                    </div>

                    {isDrifted && (
                      <div className="drift-inline-note">
                        <AlertTriangle size={13} />
                        <span>{rec.drift_reason || "关联源码实现已发生修改，建议回看复核。"}</span>
                      </div>
                    )}

                    <p className="mastery-rationale">{rec.rationale}</p>

                    {rec.manual_override && (
                      <small className="override-badge-note">
                        已手动覆盖：{rec.override_note || "用户手动调整"} · {shortTime(rec.updated_at)}
                      </small>
                    )}

                    <div className="mastery-card-actions">
                      {workspaceId && (
                        <button
                          type="button"
                          className="quiet-button quiet-button-accent"
                          onClick={() => {
                            onFocusCode({
                              workspaceId,
                              path: rec.path,
                              startLine: rec.start_line,
                              endLine: rec.end_line,
                              symbol: rec.symbol,
                              title: rec.title,
                              drifted: rec.drifted,
                            });
                            onClose();
                          }}
                        >
                          <Code2 size={13} /> 查看源码
                        </button>
                      )}

                      {!isMastered ? (
                        <button
                          type="button"
                          className="quiet-button"
                          disabled={updatingId === rec.record_id}
                          onClick={() => void handleOverride(rec, "mastered")}
                        >
                          <CheckCircle2 size={13} /> 纠错为已掌握
                        </button>
                      ) : (
                        <button
                          type="button"
                          className="quiet-button"
                          disabled={updatingId === rec.record_id}
                          onClick={() => void handleOverride(rec, "needs_review")}
                        >
                          <RotateCcw size={13} /> 标为待巩固
                        </button>
                      )}
                    </div>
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
