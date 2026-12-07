<script setup lang="ts">
import { computed, onMounted, ref } from "vue";

import {
  access,
  changePassword,
  createAccount,
  listAccounts,
  type Account,
} from "../stores/access";

const isAdmin = computed(() => access.value?.user?.role === "admin");
const accounts = ref<Account[] | null>(null);
const listError = ref("");
const currentPassword = ref("");
const newPassword = ref("");
const confirmPassword = ref("");
const passwordBusy = ref(false);
const passwordFeedback = ref("");
const passwordError = ref("");
const newUsername = ref("");
const initialPassword = ref("");
const accountBusy = ref(false);
const accountFeedback = ref("");
const accountError = ref("");

onMounted(async () => {
  if (!isAdmin.value) return;
  try {
    accounts.value = await listAccounts();
  } catch (error) {
    listError.value = error instanceof Error ? error.message : "账号列表暂时无法加载";
  }
});

async function submitPassword() {
  if (passwordBusy.value) return;
  passwordFeedback.value = "";
  passwordError.value = "";
  if (newPassword.value !== confirmPassword.value) {
    passwordError.value = "两次输入的新密码不一致";
    return;
  }
  passwordBusy.value = true;
  try {
    await changePassword(currentPassword.value, newPassword.value);
    currentPassword.value = "";
    newPassword.value = "";
    confirmPassword.value = "";
    passwordFeedback.value = "密码已更新";
  } catch (error) {
    passwordError.value = error instanceof Error ? error.message : "修改密码失败";
  } finally {
    passwordBusy.value = false;
  }
}

async function submitAccount() {
  if (!isAdmin.value || accountBusy.value) return;
  accountBusy.value = true;
  accountError.value = "";
  accountFeedback.value = "";
  try {
    const created = await createAccount(newUsername.value.trim(), initialPassword.value);
    if (accounts.value) accounts.value = [...accounts.value, created];
    newUsername.value = "";
    initialPassword.value = "";
    accountFeedback.value = `已创建账号 ${created.username}`;
  } catch (error) {
    accountError.value = error instanceof Error ? error.message : "创建账号失败";
  } finally {
    accountBusy.value = false;
  }
}
</script>

<template>
  <div class="account-page">
    <header class="account-heading">
      <h1>账号</h1>
      <span>{{ access?.user?.username }} · {{ isAdmin ? "管理员" : "普通用户" }}</span>
    </header>

    <section v-if="isAdmin" class="account-panel" aria-labelledby="accounts-title">
      <h2 id="accounts-title">账号管理</h2>
      <form class="member-form" @submit.prevent="submitAccount">
        <label class="field-group">
          <span>新用户名</span>
          <input v-model="newUsername" class="field" required :disabled="accountBusy" autocomplete="off" />
        </label>
        <label class="field-group">
          <span>初始密码</span>
          <input
            v-model="initialPassword"
            class="field"
            type="password"
            autocomplete="new-password"
            required
            :disabled="accountBusy"
          />
        </label>
        <button class="button primary" type="submit" :disabled="accountBusy">
          {{ accountBusy ? "创建中…" : "创建账号" }}
        </button>
        <p v-if="accountFeedback" class="form-result" role="status">{{ accountFeedback }}</p>
        <p v-if="accountError" class="form-result form-error" role="alert">{{ accountError }}</p>
      </form>
      <p v-if="listError" class="form-error" role="alert">{{ listError }}</p>
      <p v-else-if="!accounts" role="status">正在加载账号…</p>
      <table v-else class="accounts-table">
        <thead>
          <tr><th scope="col">用户名</th><th scope="col">权限</th></tr>
        </thead>
        <tbody>
          <tr v-for="account in accounts" :key="account.id">
            <td>{{ account.username }}</td>
            <td>{{ account.role === "admin" ? "管理员" : "普通用户" }}</td>
          </tr>
        </tbody>
      </table>
    </section>

    <section class="account-panel" aria-labelledby="password-title">
      <h2 id="password-title">修改密码</h2>
      <form class="password-form" @submit.prevent="submitPassword">
        <label class="field-group">
          <span>当前密码</span>
          <input v-model="currentPassword" class="field" type="password" autocomplete="current-password" required :disabled="passwordBusy" />
        </label>
        <label class="field-group">
          <span>新密码</span>
          <input v-model="newPassword" class="field" type="password" autocomplete="new-password" required :disabled="passwordBusy" />
        </label>
        <label class="field-group">
          <span>确认新密码</span>
          <input v-model="confirmPassword" class="field" type="password" autocomplete="new-password" required :disabled="passwordBusy" />
        </label>
        <button class="button primary" type="submit" :disabled="passwordBusy">
          {{ passwordBusy ? "保存中…" : "保存新密码" }}
        </button>
        <p v-if="passwordFeedback" class="form-result" role="status">{{ passwordFeedback }}</p>
        <p v-if="passwordError" class="form-result form-error" role="alert">{{ passwordError }}</p>
      </form>
    </section>
  </div>
</template>

<style scoped>
.account-page {
  width: min(100%, 820px);
  margin-inline: auto;
  display: grid;
  gap: 18px;
}

.account-heading {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  padding: 8px 2px 0;
}

.account-heading h1,
.account-panel h2 {
  margin: 0;
}

.account-heading h1 { font-size: 1.7rem; }
.account-heading span { color: var(--text-soft); }
.account-panel h2 { font-size: 1.18rem; }

.account-panel {
  display: grid;
  gap: 18px;
  padding: clamp(16px, 4vw, 25px);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  background: var(--surface-strong);
}

.member-form {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr)) auto;
  align-items: end;
  gap: 12px;
}

.password-form {
  display: grid;
  justify-items: start;
  width: min(100%, 400px);
  gap: 14px;
}

.password-form label { width: 100%; }
.form-result { grid-column: 1 / -1; margin: 0; color: var(--success); }
.form-error { color: var(--danger); }

.accounts-table { width: 100%; border-collapse: collapse; table-layout: fixed; }
.accounts-table th,
.accounts-table td {
  border-bottom: 1px solid var(--border);
  padding: 10px 4px;
  text-align: left;
  overflow-wrap: anywhere;
}
.accounts-table th { color: var(--text-soft); font-weight: 600; }

@media (max-width: 680px) {
  .member-form { grid-template-columns: 1fr; }
}
</style>
