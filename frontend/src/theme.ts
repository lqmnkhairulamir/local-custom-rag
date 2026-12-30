import { useEffect, useState } from 'react';
export type Theme = 'system' | 'light' | 'dark';
export function useTheme() {
  const [theme, setTheme] = useState<Theme>(() => { try { const value = localStorage.getItem('atlas-theme'); return value === 'light' || value === 'dark' ? value : 'system'; } catch { return 'system'; } });
  const [resolvedTheme, setResolvedTheme] = useState<'light' | 'dark'>(() => theme === 'system' ? (window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light') : theme);
  useEffect(() => { const media = window.matchMedia('(prefers-color-scheme: dark)'); const apply = () => { const resolved = theme === 'system' ? (media.matches ? 'dark' : 'light') : theme; document.documentElement.dataset.theme = resolved; setResolvedTheme(resolved); }; apply(); media.addEventListener('change', apply); try { localStorage.setItem('atlas-theme', theme); } catch { /* Storage can be disabled. */ } return () => media.removeEventListener('change', apply); }, [theme]);
  return [theme, setTheme, resolvedTheme] as const;
}
