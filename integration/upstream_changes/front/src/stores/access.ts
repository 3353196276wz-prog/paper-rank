import { ref, shallowRef } from "vue";

export interface Account {
  id: string;
  username: string;
  role: "admin" | "member";
}

interface AccessSnapshot {
  enabled: boolean;
  user: Account | null;
}

export const access = shallowRef<AccessSnapshot | null>(null);
export const accessError = ref("");
let version = 0;
let loadingAccess: Promise<AccessSnapshot | null> | null = null;
let checkingAccess: Promise<AccessSnapshot | null> | null = null;

export function accessVersion() {
  return version;
}

function updateAccess(snapshot: AccessSnapshot) {
  if (snapshot.enabled !== access.value?.enabled || snapshot.user?.id !== access.value?.user?.id) {
    version += 1;
  }
  access.value = snapshot;
  return snapshot;
}

export function expireAccess(requestVersion: number) {
  if (requestVersion === version && access.value?.enabled && access.value.user) {
    updateAccess({ enabled: true, user: null });
  }
}

export function isPublicWalk(routeName: unknown, walk: unknown) {
  return routeName === "sessions" && (walk === "rdma" || walk === "fewrel");
}

async function request<T>(path = "", body?: object): Promise<T> {
  const requestVersion = version;
  const response = await fetch(`/api/access${path}`, {
    cache: "no-store",
    credentials: "same-origin",
    ...(body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }),
  });
  const data = (await response.json().catch(() => null)) as (T & {
    error?: { message?: string };
    detail?: string | { message?: string };
  }) | null;
  if (!response.ok || data === null) {
    if (response.status === 401 && path) recheckAccess(requestVersion);
    const detail = typeof data?.detail === "string" ? data.detail : data?.detail?.message;
    throw new Error(data?.error?.message || detail || "暂时无法连接账号服务");
  }
  return data;
}

export function loadAccess(): Promise<AccessSnapshot | null> {
  if (access.value) return Promise.resolve(access.value);
  if (loadingAccess) return loadingAccess;
  accessError.value = "";
  loadingAccess = request<AccessSnapshot>()
    .then(updateAccess)
    .catch((error: unknown) => {
      accessError.value = error instanceof Error ? error.message : "无法读取登录状态";
      return null;
    })
    .finally(() => {
      loadingAccess = null;
    });
  return loadingAccess;
}

export function recheckAccess(requestVersion: number) {
  if (requestVersion !== version || !access.value?.user || checkingAccess) return;
  checkingAccess = request<AccessSnapshot>()
    .then((snapshot) => (requestVersion === version ? updateAccess(snapshot) : null))
    .catch(() => null)
    .finally(() => {
      checkingAccess = null;
    });
}

export async function logIn(username: string, password: string) {
  return updateAccess(await request<AccessSnapshot>("/login", { username, password }));
}

export async function logOut() {
  const requestVersion = version;
  const snapshot = await request<AccessSnapshot>("/logout", {});
  if (requestVersion === version) updateAccess(snapshot);
}

export async function changePassword(currentPassword: string, newPassword: string) {
  const requestVersion = version;
  const snapshot = await request<AccessSnapshot>("/password", {
    current_password: currentPassword,
    new_password: newPassword,
  });
  if (requestVersion === version) updateAccess(snapshot);
}

export async function listAccounts() {
  return (await request<{ users: Account[] }>("/users")).users;
}

export async function createAccount(username: string, password: string) {
  return (await request<{ user: Account }>("/users", { username, password })).user;
}
