const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
).replace(/\/+$/, '')

async function requestJson(url, options, fallbackMessage) {
  let response

  try {
    response = await fetch(url, options)
  } catch {
    throw new Error(
      'Unable to reach the MotionJudge backend. Check your connection and try again.'
    )
  }

  let result

  try {
    result = await response.json()
  } catch {
    throw new Error(
      response.ok
        ? 'The backend returned an invalid response.'
        : fallbackMessage
    )
  }

  if (!response.ok) {
    throw new Error(
      typeof result?.detail === 'string'
        ? result.detail
        : fallbackMessage
    )
  }

  return result
}

export async function checkBackendHealth() {
  return requestJson(
    `${API_BASE_URL}/health`,
    {},
    'Unable to connect to MotionJudge backend.'
  )
}

export async function predictMotionPreference(payload) {
  return requestJson(
    `${API_BASE_URL}/predict`,
    {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
    },
    'Motion preference prediction failed.'
  )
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

  return requestJson(
    `${API_BASE_URL}/predict/upload`,
    {
      method: 'POST',
      body: formData,
    },
    'Automated motion prediction failed.'
  )
}