<script setup lang="ts">
import { LogIn } from "lucide-vue-next";
import { ref } from "vue";
import { RouterLink, useRoute, useRouter } from "vue-router";

import { logIn } from "../stores/access";

const route = useRoute();
const router = useRouter();
const username = ref("");
const password = ref("");
const loading = ref(false);
const errorMessage = ref("");

async function submitLogin() {
  if (loading.value) return;
  loading.value = true;
  errorMessage.value = "";
  try {
    await logIn(username.value.trim(), password.value);
    const next = route.query.next;
    await router.replace(
      typeof next === "string" && /^\/(?:sessions|settings|account)(?:[?#]|$)/.test(next) ? next : "/sessions",
    );
  } catch (error) {
    errorMessage.value = error instanceof Error ? error.message : "登录失败，请重试";
  } finally {
    password.value = "";
    loading.value = false;
  }
}
</script>

<template>
  <main class="login-page">
    <section class="login-card" aria-labelledby="login-title">
      <div class="brand-lockup">
        <div class="brand-mark" aria-hidden="true">PA</div>
        <strong>Paper-Agent</strong>
      </div>
      <h1 id="login-title">登录工作台</h1>
      <form class="login-form" @submit.prevent="submitLogin">
        <label class="field-group">
          <span>用户名</span>
          <input v-model="username" class="field" autocomplete="username" required :disabled="loading" />
        </label>
        <label class="field-group">
          <span>密码</span>
          <input
            v-model="password"
            class="field"
            type="password"
            autocomplete="current-password"
            required
            :disabled="loading"
          />
        </label>
        <p v-if="errorMessage" class="login-error" role="alert">{{ errorMessage }}</p>
        <button class="button primary" type="submit" :disabled="loading">
          <LogIn :size="17" aria-hidden="true" />
          {{ loading ? "登录中…" : "登录" }}
        </button>
      </form>
      <RouterLink class="login-demo" to="/sessions?walk=rdma">查看 RDMA 回放</RouterLink>
    </section>
  </main>
</template>

<style scoped>
.login-page {
  min-height: 100dvh;
  display: grid;
  place-items: center;
  padding: 20px;
}

.login-card {
  width: min(100%, 420px);
  padding: clamp(22px, 6vw, 36px);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  background: var(--surface-strong);
  box-shadow: var(--shadow-lg);
}

.login-card h1 {
  margin: 24px 0 20px;
  font-size: 1.65rem;
}

.login-form {
  display: grid;
  gap: 16px;
}

.login-error {
  margin: 0;
  color: var(--danger);
}

.login-demo {
  display: inline-block;
  margin-top: 20px;
  font-size: .9rem;
  color: var(--accent);
}

.login-demo:hover {
  text-decoration: underline;
}
</style>
