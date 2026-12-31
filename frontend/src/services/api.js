const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
).replace(/\/+$/, '')

export async function checkBackendHealth() {
  const response = await fetch(`${API_BASE_URL}/health`)

  if (!response.ok) {
    throw new Error('Unable to connect to MotionJudge backend.')
  }

  return response.json()
}

export async function predictMotionPreference(payload) {
  const response = await fetch(`${API_BASE_URL}/predict`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(payload),
  })

  const result = await response.json()

  if (!response.ok) {
    throw new Error(
      typeof result.detail === 'string'
        ? result.detail
        : 'Motion preference prediction failed.'
    )
  }

  return result
}

export async function predictMotionPreferenceFromFiles({
  model,
  motionA,
  motionB,
  videoA,
  videoB,
}) {
  const formData = new FormData()

  formData.append('model', model)
  formData.append('motion_a', motionA)
  formData.append('motion_b', motionB)

  if (model === 'fusion') {
    formData.append('video_a', videoA)
    formData.append('video_b', videoB)
  }

  const response = await fetch(`${API_BASE_URL}/predict/upload`, {
    method: 'POST',
    body: formData,
  })

  const result = await response.json()

  if (!response.ok) {
    throw new Error(
      typeof result.detail === 'string'
        ? result.detail
        : 'Automated motion prediction failed.'
    )
  }

  return result
}
