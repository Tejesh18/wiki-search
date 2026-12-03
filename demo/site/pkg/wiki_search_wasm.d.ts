/* tslint:disable */
/* eslint-disable */
export class Engine {
  free(): void;
  /**
   * Build the inverted index from the passages JSON ([{t: title, x: text}, ...]).
   */
  constructor(passages_json: string);
  num_docs(): number;
  num_terms(): number;
  /**
   * BM25 top-k. Returns [doc0, score0, doc1, score1, ...] as a flat array.
   */
  bm25(query: string, k: number): Float32Array;
  /**
   * Load int8 passage vectors (row-major, `dim` per passage).
   */
  set_vectors(bytes: Uint8Array, dim: number): void;
  /**
   * Exact dense top-k for a normalized query vector (cosine = dot product).
   */
  dense(query: Float32Array, k: number): Float32Array;
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
  readonly memory: WebAssembly.Memory;
  readonly __wbg_engine_free: (a: number, b: number) => void;
  readonly engine_new: (a: number, b: number) => [number, number, number];
  readonly engine_num_docs: (a: number) => number;
  readonly engine_num_terms: (a: number) => number;
  readonly engine_bm25: (a: number, b: number, c: number, d: number) => [number, number];
  readonly engine_set_vectors: (a: number, b: number, c: number, d: number) => void;
  readonly engine_dense: (a: number, b: number, c: number, d: number) => [number, number];
  readonly __wbindgen_export_0: WebAssembly.Table;
  readonly __wbindgen_malloc: (a: number, b: number) => number;
  readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
  readonly __externref_table_dealloc: (a: number) => void;
  readonly __wbindgen_free: (a: number, b: number, c: number) => void;
  readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;
/**
* Instantiates the given `module`, which can either be bytes or
* a precompiled `WebAssembly.Module`.
*
* @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
*
* @returns {InitOutput}
*/
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
* If `module_or_path` is {RequestInfo} or {URL}, makes a request and
* for everything else, calls `WebAssembly.instantiate` directly.
*
* @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
*
* @returns {Promise<InitOutput>}
*/
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
