const WORLD_NAME_STORAGE_KEY = 'neurogenesis.3d.world_name.v3';

export function loadPersistedWorldName(): string | null {
  try {
    return localStorage.getItem(WORLD_NAME_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function persistWorldName(name: string | null) {
  try {
    if (name === null) localStorage.removeItem(WORLD_NAME_STORAGE_KEY);
    else localStorage.setItem(WORLD_NAME_STORAGE_KEY, name);
  } catch {
    return;
  }
}
