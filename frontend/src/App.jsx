import { useEffect, useState } from "react";
import AuthBar, { useSession } from "./AuthBar";
import ScanPanel from "./ScanPanel";
import ChatPanel from "./ChatPanel";
import { api, authEnabled, supabase } from "./api";

export default function App() {
  const { session, ready } = useSession();
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState("");

  useEffect(() => {
    let cancelled = false;
    api("/health")
      .then((h) => { if (!cancelled) setHealth(h); })
      .catch((e) => { if (!cancelled) setHealthError(e.message); });
    return () => { cancelled = true; };
  }, []);

  async function signOut() {
    await supabase.auth.signOut();
  }

  if (!ready) {
    return <div className="app"><p className="muted">Loading…</p></div>;
  }

  const offline = healthError && !health;

  return (
    <div className="app">
      <header>
        <div>
          <h1>Lung screening assistant</h1>
          <p className="subtitle muted">
            Research prototype · not a medical device
          </p>
        </div>
        <AuthBar session={session} onSignOut={signOut} />
      </header>

      {offline ? (
        <section className="card error-card">
          <h2>Backend not reachable</h2>
          <p>The page loaded, but the API did not respond.</p>
          <p className="muted small">
            Start everything with <code>python dev.py</code> from the project root.
          </p>
          <p className="error">{healthError}</p>
        </section>
      ) : (
        <>
          {health?.demo_mode && (
            <div className="banner info">
              Local demo mode — no login required, nothing is saved to the cloud.
            </div>
          )}
          {health?.model?.is_demo && (
            <div className="banner warn">
              The loaded model is trained on synthetic images, not patient data.
              Built so the app runs out of the box.
            </div>
          )}
          {health && !health.chat?.llm_key_present && (
            <div className="banner info">
              Chat runs in offline mode (no AI key). It gives general guidance only.
            </div>
          )}
          {authEnabled && !session && (
            <div className="banner info">
              Sign in to upload scans and save your conversations.
            </div>
          )}

          <main className="grid">
            <ScanPanel />
            <ChatPanel />
          </main>

          <footer className="foot muted small">
            {health?.model?.model_loaded
              ? `Model loaded · ${health.model.n_features} features`
              : "No model loaded"}
            {health?.supabase ? " · cloud storage connected" : " · nothing stored"}
          </footer>
        </>
      )}
    </div>
  );
}
