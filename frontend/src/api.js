/**
 * API client.
 *
 * Supabase is optional. If the two VITE_SUPABASE_* variables are absent, the
 * app runs in local demo mode: no login screen, and the backend treats every
 * request as one local user.
 */
import { createClient } from "@supabase/supabase-js";

const SUPA_URL = import.meta.env.VITE_SUPABASE_URL || "";
const SUPA_KEY = import.meta.env.VITE_SUPABASE_ANON_KEY || "";

export const authEnabled = Boolean(SUPA_URL && SUPA_KEY);
export const supabase = authEnabled ? createClient(SUPA_URL, SUPA_KEY) : null;

// Using a relative path by default means the app works whether it is opened
// through Vite's proxy (:5173) or served by Flask (:5000).
export const API = import.meta.env.VITE_API_BASE || "/api";

export async function api(path, options = {}) {
  const headers = { ...(options.headers || {}) };

  if (authEnabled) {
    const { data } = await supabase.auth.getSession();
    const token = data?.session?.access_token;
    if (token) headers.Authorization = `Bearer ${token}`;
  }

  const isForm = options.body instanceof FormData;
  if (options.body && !isForm) headers["Content-Type"] = "application/json";

  const res = await fetch(`${API}${path}`, { ...options, headers });
  const text = await res.text();

  let json;
  try {
    json = text ? JSON.parse(text) : {};
  } catch {
    throw new Error(`Server returned a non-JSON response (${res.status})`);
  }
  if (!res.ok) throw new Error(json.error || `Request failed (${res.status})`);
  return json;
}
