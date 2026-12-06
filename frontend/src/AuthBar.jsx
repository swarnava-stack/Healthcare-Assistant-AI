import { useEffect, useState } from "react";
import { authEnabled, supabase } from "./api";

/** Sign-in box. Rendered only when Supabase is configured. */
export default function AuthBar({ session, onSignOut }) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [signup, setSignup] = useState(false);
  const [msg, setMsg] = useState("");
  const [busy, setBusy] = useState(false);

  if (!authEnabled) return null;

  if (session) {
    return (
      <div className="authbar">
        <span className="who">{session.user.email}</span>
        <button className="ghost" onClick={onSignOut}>Sign out</button>
      </div>
    );
  }

  async function submit(e) {
    e.preventDefault();
    setBusy(true);
    setMsg("");
    const { error } = signup
      ? await supabase.auth.signUp({ email, password })
      : await supabase.auth.signInWithPassword({ email, password });
    setBusy(false);
    if (error) setMsg(error.message);
    else if (signup) setMsg("Check your email to confirm, then sign in.");
  }

  return (
    <form className="authbar" onSubmit={submit}>
      <input type="email" placeholder="email" value={email}
             onChange={(e) => setEmail(e.target.value)} required />
      <input type="password" placeholder="password (6+) " value={password}
             onChange={(e) => setPassword(e.target.value)} required minLength={6} />
      <button disabled={busy}>{signup ? "Create account" : "Sign in"}</button>
      <button type="button" className="ghost" onClick={() => setSignup(!signup)}>
        {signup ? "Have an account?" : "New here?"}
      </button>
      {msg && <p className="msg">{msg}</p>}
    </form>
  );
}

/** Small hook so App doesn't have to care whether auth is on. */
export function useSession() {
  const [session, setSession] = useState(null);
  const [ready, setReady] = useState(!authEnabled);

  useEffect(() => {
    if (!authEnabled) return;
    supabase.auth.getSession().then(({ data }) => {
      setSession(data.session);
      setReady(true);
    });
    const { data: sub } = supabase.auth.onAuthStateChange((_e, s) => setSession(s));
    return () => sub.subscription.unsubscribe();
  }, []);

  return { session, ready };
}
