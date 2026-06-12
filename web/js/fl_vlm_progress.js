import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const STYLES = `
  .flvlm-widget {
    background: #17181c;
    border: 1px solid #2a2d34;
    border-radius: 8px;
    color: #f4f4f5;
    display: flex;
    flex-direction: column;
    font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif;
    gap: 8px;
    min-height: 178px;
    padding: 10px;
    box-sizing: border-box;
  }
  .flvlm-widget * { box-sizing: border-box; }
  .flvlm-header {
    align-items: center;
    display: flex;
    gap: 8px;
    justify-content: space-between;
  }
  .flvlm-title {
    font-size: 11px;
    font-weight: 700;
    line-height: 1.2;
  }
  .flvlm-badge {
    background: #0ea5e9;
    border-radius: 999px;
    color: white;
    font-size: 10px;
    font-variant-numeric: tabular-nums;
    font-weight: 700;
    line-height: 1;
    max-width: 150px;
    overflow: hidden;
    padding: 4px 7px;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .flvlm-bar {
    background: #27272a;
    border-radius: 999px;
    height: 9px;
    overflow: hidden;
    width: 100%;
  }
  .flvlm-fill {
    background: linear-gradient(90deg, #0ea5e9, #22c55e);
    height: 100%;
    transition: width 140ms linear;
    width: 0%;
  }
  .flvlm-meta {
    color: #cbd5e1;
    display: grid;
    font-size: 10px;
    font-variant-numeric: tabular-nums;
    gap: 5px;
    grid-template-columns: 1fr 1fr;
    line-height: 1.25;
  }
  .flvlm-message {
    color: #e5e7eb;
    font-size: 10px;
    line-height: 1.3;
    min-height: 26px;
  }
  .flvlm-logs {
    background: #101114;
    border: 1px solid #27272a;
    border-radius: 6px;
    color: #a1a1aa;
    display: flex;
    flex-direction: column;
    font-size: 9px;
    gap: 3px;
    line-height: 1.25;
    max-height: 74px;
    overflow: hidden;
    padding: 6px;
  }
  .flvlm-log {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
`;

class VLMProgressWidget {
  constructor(container) {
    this.injectStyles();
    this.element = document.createElement("div");
    this.element.className = "flvlm-widget";
    this.element.innerHTML = `
      <div class="flvlm-header">
        <span class="flvlm-title">VLM Inference</span>
        <span class="flvlm-badge" data-role="stage">idle</span>
      </div>
      <div class="flvlm-bar"><div class="flvlm-fill" data-role="fill"></div></div>
      <div class="flvlm-meta">
        <span data-role="progress">0 / -</span>
        <span data-role="elapsed">0.0s</span>
        <span data-role="images">images -</span>
        <span data-role="budget">budget -</span>
        <span data-role="tokens">tokens -</span>
        <span data-role="generated">generated -</span>
      </div>
      <div class="flvlm-message" data-role="message">Run to see VLM processing details.</div>
      <div class="flvlm-logs" data-role="logs"></div>
    `;
    this.stageEl = this.element.querySelector('[data-role="stage"]');
    this.fillEl = this.element.querySelector('[data-role="fill"]');
    this.progressEl = this.element.querySelector('[data-role="progress"]');
    this.elapsedEl = this.element.querySelector('[data-role="elapsed"]');
    this.imagesEl = this.element.querySelector('[data-role="images"]');
    this.budgetEl = this.element.querySelector('[data-role="budget"]');
    this.tokensEl = this.element.querySelector('[data-role="tokens"]');
    this.generatedEl = this.element.querySelector('[data-role="generated"]');
    this.messageEl = this.element.querySelector('[data-role="message"]');
    this.logsEl = this.element.querySelector('[data-role="logs"]');
    container.appendChild(this.element);
  }

  injectStyles() {
    const id = "flvlm-progress-styles";
    if (document.getElementById(id)) return;
    const style = document.createElement("style");
    style.id = id;
    style.textContent = STYLES;
    document.head.appendChild(style);
  }

  reset() {
    this.stageEl.textContent = "starting";
    this.fillEl.style.width = "0%";
    this.progressEl.textContent = "0 / -";
    this.elapsedEl.textContent = "0.0s";
    this.imagesEl.textContent = "images -";
    this.budgetEl.textContent = "budget -";
    this.tokensEl.textContent = "tokens -";
    this.generatedEl.textContent = "generated -";
    this.messageEl.textContent = "Waiting for backend progress...";
    this.logsEl.textContent = "";
  }

  update(detail) {
    const value = Number(detail.value || 0);
    const max = Math.max(1, Number(detail.max || 1));
    const pct = Math.max(0, Math.min(100, (value / max) * 100));
    this.stageEl.textContent = detail.status === "done" ? "done" : (detail.stage || "running");
    this.fillEl.style.width = `${pct}%`;
    this.progressEl.textContent = `${value} / ${max}`;
    this.elapsedEl.textContent = `${Number(detail.elapsed || 0).toFixed(1)}s`;
    this.messageEl.textContent = detail.message || "";

    if (detail.image_count) {
      this.imagesEl.textContent = `${detail.image_count} img ${detail.image_width || "-"}x${detail.image_height || "-"}`;
    }
    if (detail.effective_max_pixels) {
      this.budgetEl.textContent = `max px ${formatNumber(detail.effective_max_pixels)}`;
    }
    if (detail.input_token_count) {
      this.tokensEl.textContent = `tokens ${formatNumber(detail.input_token_count)}`;
    }
    if (detail.max_new_tokens) {
      this.generatedEl.textContent = `gen ${detail.generated_tokens || 0}/${detail.max_new_tokens}`;
    } else if (detail.generated_token_count) {
      this.generatedEl.textContent = `gen ${detail.generated_token_count}`;
    }

    const logs = Array.isArray(detail.logs) ? detail.logs.slice(-6) : [];
    this.logsEl.innerHTML = "";
    for (const log of logs) {
      const row = document.createElement("div");
      row.className = "flvlm-log";
      row.textContent = `${Number(log.elapsed || 0).toFixed(1)}s ${log.stage}: ${log.message}`;
      this.logsEl.appendChild(row);
    }
  }

  dispose() {
    this.element?.remove();
  }
}

function formatNumber(value) {
  return Number(value || 0).toLocaleString();
}

const INSTANCES = new Map();

app.registerExtension({
  name: "ComfyUI.FL_VLM.Progress",
  nodeCreated(node) {
    const comfyClass = (node.constructor && node.constructor.comfyClass) || "";
    if (comfyClass !== "FL_VLM_ImageInference") return;

    const container = document.createElement("div");
    container.style.width = "100%";
    container.style.minHeight = "178px";

    const widget = node.addDOMWidget("vlm_progress", "flvlm-progress", container, {
      getMinHeight: () => 210,
      hideOnZoom: false,
      serialize: false,
    });

    const [oldW, oldH] = node.size;
    node.setSize([Math.max(oldW, 380), Math.max(oldH, 760)]);

    setTimeout(() => {
      INSTANCES.set(node.id, new VLMProgressWidget(container));
    }, 50);

    widget.onRemove = () => {
      const inst = INSTANCES.get(node.id);
      if (inst) {
        inst.dispose();
        INSTANCES.delete(node.id);
      }
    };
  },
});

api.addEventListener("executing", (event) => {
  const detail = event.detail;
  if (!detail || !detail.node) return;
  const inst = INSTANCES.get(parseInt(detail.node, 10));
  if (inst) inst.reset();
});

api.addEventListener("fl_vlm_progress", (event) => {
  const detail = event.detail;
  if (!detail || detail.node == null) return;
  const inst = INSTANCES.get(parseInt(detail.node, 10));
  if (inst) inst.update(detail);
});
