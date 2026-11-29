// Live sessions still being saved. Home marks the save when a session ends; History shows a loading row until it is
// done, then reads the sessions again (leaving Home ends the session, so History can open before the save finishes).
import { ref } from 'vue'

export const pendingSaves = ref(0)

export function trackSave(promise) {
  pendingSaves.value += 1
  const done = () => { pendingSaves.value -= 1 }
  promise.then(done, done)
}
