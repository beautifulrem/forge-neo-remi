/**
 * Options the server reads when answering `/networks` (the preset for "compatible" and
 * the mismatch badges, the LoRA prompt's weight and name, hidden folders).
 * Kept dependency-free so `ws-bridge` does not pull `networks/queries.ts` into the shell.
 */
export const NETWORK_OPTION_KEYS: ReadonlySet<string> = new Set([
  "forge_preset",
  "extra_networks_default_multiplier",
  "lora_preferred_name",
  "extra_networks_hidden_models",
  "extra_networks_show_hidden_directories",
])

/** Whether an `options.changed` event (keys unknown: anything) makes the network lists stale. */
export const networksFollowOptions = (keys: readonly string[] | undefined) => !keys || keys.some((key) => NETWORK_OPTION_KEYS.has(key))
