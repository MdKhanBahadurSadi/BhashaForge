export interface Stage {
  id: string;
  name: string;
  name_bn: string;
  description: string;
  status: "built" | "demo" | "gpu-pending" | "running";
  status_note: string;
}

export interface TrainingInfo {
  smoke: { status: string; loss: number; rows: number; gpu: string };
  strong: { status: string; started: string; cpt: string; sft: string; note_bn: string };
  max: { status: string; note_bn: string };
}

export interface LocalModelInfo {
  adapter_present: boolean;
  adapter_dir: string | null;
  step: number | null;
  total_steps: number;
  partial: boolean;
  deps_available: boolean;
  loaded: boolean;
  loading: boolean;
  error: string | null;
  base_model: string;
  device: string;
}

export interface Overview {
  project: string;
  tagline_bn: string;
  mode: "demo" | "live" | "partial" | "local";
  honest_note_bn: string;
  training?: TrainingInfo;
  local_model?: LocalModelInfo;
  stages: Stage[];
}

export interface BenchCategory {
  id: string;
  name: string;
  name_bn: string;
  base_score: number;
  tuned_score: number;
  items: number;
}

export interface BhashaBench {
  sample: boolean;
  note_bn: string;
  run_status: string;
  categories: BenchCategory[];
}

export interface ParetoPoint {
  label: string;
  size_gb: number;
  score: number;
  tokens_per_sec: number;
}

export interface Pareto {
  sample: boolean;
  note_bn: string;
  points: ParetoPoint[];
}

export interface TokenizerRow {
  tokenizer: string;
  vocab_size: number;
  fertility_tokens_per_word: number;
  bytes_per_token: number;
  chars_per_token: number;
}

export interface TokenizerAudit {
  sample: boolean;
  note_bn: string;
  method: string;
  method_note_bn: string;
  corpus: string;
  rows: TokenizerRow[];
}

export interface ChatResponse {
  reply: string;
  mode: "demo" | "live" | "partial" | "local";
  note_bn?: string;
  model?: string;
  step?: number | null;
  total_steps?: number;
}

async function getJson<T>(path: string): Promise<T> {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path} → HTTP ${res.status}`);
  return (await res.json()) as T;
}

export const fetchOverview = () => getJson<Overview>("/api/overview");
export const fetchBhashaBench = () => getJson<BhashaBench>("/api/bhashabench");
export const fetchPareto = () => getJson<Pareto>("/api/pareto");
export const fetchTokenizerAudit = () =>
  getJson<TokenizerAudit>("/api/tokenizer-audit");

export async function sendChat(message: string): Promise<ChatResponse> {
  const res = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message }),
  });
  if (!res.ok) throw new Error(`/api/chat → HTTP ${res.status}`);
  return (await res.json()) as ChatResponse;
}
