import { useEffect, useState } from 'react';

export type ReadState<T> = { data: T | null; loading: boolean; error: string | null };

type ReadOptions = {
  revision?: number | string | null;
  retain?: boolean;
  fallback?: string;
};

const idle = { data: null, loading: false, error: null };

export function useRead<Key, T>(
  key: Key | null,
  read: (key: Key) => Promise<T>,
  { revision, retain = false, fallback = 'read failed' }: ReadOptions = {},
): ReadState<T> {
  const [state, setState] = useState<ReadState<T>>(idle);

  useEffect(() => {
    if (key == null) return;
    let current = true;
    setState(prev => ({ data: retain ? prev.data : null, loading: true, error: null }));
    void read(key).then(
      data => {
        if (current) setState({ data, loading: false, error: null });
      },
      (err: unknown) => {
        if (!current) return;
        const error = err instanceof Error ? err.message : fallback;
        setState(prev => ({ ...prev, loading: false, error }));
      },
    );
    return () => { current = false; };
  }, [key, read, revision, retain, fallback]);

  return key == null ? idle : state;
}
