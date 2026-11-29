<script setup>
// System info: per model the app infers with, its feature, who made it, the model and where it is loaded from.
import { onMounted, ref } from 'vue'
import { fetchSystemModels } from '../api.js'

const data = ref(null)
const loading = ref(false)
async function load() {
  loading.value = true
  data.value = await fetchSystemModels()
  loading.value = false
}
onMounted(load)
</script>

<template>
  <div class="page">
    <header class="topbar">
      <h1>System info</h1>
      <button class="btn" type="button" :disabled="loading" @click="load">{{ loading ? 'Checking…' : 'Check again' }}</button>
    </header>

    <p v-if="data?.offline" class="notice">The backend is not running, so the model files cannot be read. Start uvicorn.</p>

    <section class="card roster">
      <header class="card-head">
        <h2>Inference models</h2>
      </header>
      <table>
        <thead>
          <tr><th>Feature</th><th>Made by</th><th>Model</th><th>Location</th></tr>
        </thead>
        <tbody>
          <tr v-for="m in data?.models ?? []" :key="m.key">
            <td><strong>{{ m.feature }}</strong></td>
            <td>{{ m.owner }}</td>
            <td>{{ m.model }}</td>
            <td class="mono">
              <div v-for="f in m.files ?? [m]" :key="f.key">{{ f.file }}<span v-if="!f.found" class="yesno no">Missing</span></div>
            </td>
          </tr>
          <tr v-if="data && !data.models.length"><td colspan="4" class="empty">No model information.</td></tr>
        </tbody>
      </table>
    </section>
  </div>
</template>

<style scoped>
td.mono { word-break: break-all; }
</style>
