// The question being typed, kept in sessionStorage so a reload or an accidental
// refresh does not lose it. Storage can be blocked or cleared at any time, so
// every access is guarded and the app works the same without it.

const KEY = "sqlforge-draft";

export function loadDraft(): string {
  try {
    return sessionStorage.getItem(KEY) ?? "";
  } catch {
    return "";
  }
}

export function saveDraft(question: string): void {
  try {
    if (question) sessionStorage.setItem(KEY, question);
    else sessionStorage.removeItem(KEY);
  } catch {
    // Storage unavailable: the draft lasts for this page view only.
  }
}
