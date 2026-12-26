import { modelSpec, ModelSpec } from "../registry.js";
import { Provider, TierLimit } from "./base.js";

/** NVIDIA NIM — OpenAI-compatible; free access with an NVIDIA developer account,
 * for prototyping and testing. */
export class NIM extends Provider {
  static providerName = "nim";
  static baseUrl = "https://integrate.api.nvidia.com/v1";
  static tiers: Record<string, TierLimit> = {
    free: { rpm: 40, rpd: null },
  };
  // Checked live 2026-12-07: every id below answered a chat and a tool call on
  // a free key. NVIDIA retires ids often (four of the six listed in October
  // reached end of life by 2026-11-18, HTTP 410); a retired one is benched at
  // runtime. /models also lists embedders, classifiers and ids that 404 for a
  // free account, so discovery stays off and this list is curated. The two
  // plain models lead; the others think first, so they need room in max_tokens.
  static defaultModels: ModelSpec[] = [
    modelSpec("nvidia/nemotron-3.5-bolt-e4b", ["chat", "small", "fast", "tools"]),
    modelSpec("poolside/laguna-xs-2.1", ["chat", "small", "fast", "tools"]),
    modelSpec("nvidia/nemotron-3.5-super-vl-120b-a12b", ["chat", "large", "tools", "vision", "reasoning"]),
    modelSpec("nvidia/nemotron-3.5-lightning-30b-a3b", ["chat", "fast", "tools", "reasoning"]),
    modelSpec("nvidia/nemotron-3-ultra-550b-a55b", ["chat", "large", "tools", "reasoning"]),
    modelSpec("nvidia/nemotron-3-nano-omni-30b-a3b-reasoning", ["chat", "small", "fast", "tools", "reasoning"]),
    modelSpec("minimaxai/minimax-m3.1-flash", ["chat", "fast", "tools", "reasoning"]),
    modelSpec("thinkingmachines/inkling-2-small", ["chat", "small", "fast", "tools", "reasoning"]),
  ];

  /** "none" stopped the thinking of the three nemotron thinkers that answered on
   * 2026-12-27. The other models were not answering that day, so nothing is
   * known about them and they are left alone. */
  reasoningOff(modelId: string): Record<string, any>[] {
    const spec = this.models.find((m) => m.id === modelId);
    return modelId.includes("nemotron") && spec?.tags.includes("reasoning") ? [{ reasoning_effort: "none" }] : [];
  }
}
