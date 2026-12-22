import { useEffect, useState, useSyncExternalStore } from 'react';
import { createWorldSession } from '../session';

export function useWorld() {
  const [session] = useState(createWorldSession);
  useEffect(session.start, [session]);
  return useSyncExternalStore(session.subscribe, session.getSnapshot, session.getSnapshot);
}

export type WorldController = ReturnType<typeof useWorld>;
