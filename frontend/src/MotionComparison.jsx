import { useState } from 'react'
import {
  predictMotionPreference,
  predictMotionPreferenceFromFiles,
} from './services/api'

const kinematicFeatures = [
  'root_path_length',
  'root_net_displacement',
  'root_step_std',
  'root_step_p95',
  'joint_angular_step_mean',
  'joint_angular_step_std',
  'joint_angular_step_p95',
  'joint_angular_step_max',
  'root_acceleration_proxy_mean',
]

const fusionFeatures = [
  'global_mean_flow',
  'mean_dynamic_flow',
  'median_dynamic_flow',
  'dynamic_flow_std',
  'dynamic_flow_p95',
  'dynamic_flow_max',
  'moving_pixel_ratio_1px',
  'dynamic_region_fraction',
  'temporal_flow_variation',
  'flow_field_change_mean',
  'background_flow_mean',
  'articulation_mean_angle',
  'articulation_median_angle',
  'articulation_p95_angle',
  'articulation_max_angle',
  'articulation_angle_std',
  'articulation_moving_joint_ratio',
  'articulation_temporal_variation',
]

const MAX_FILE_SIZE = 100 * 1024 * 1024

function MotionComparison() {
  const [model, setModel] = useState('kinematic')
  const [mode, setMode] = useState('upload')
  const [featuresA, setFeaturesA] = useState(Array(9).fill(''))
  const [featuresB, setFeaturesB] = useState(Array(9).fill(''))
  const [files, setFiles] = useState({
    motionA: null,
    motionB: null,
    videoA: null,
    videoB: null,
  })

  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  const featureNames =
    model === 'kinematic' ? kinematicFeatures : fusionFeatures

  function changeModel(value) {
    setModel(value)
    const count = value === 'kinematic' ? 9 : 18

    setFeaturesA(Array(count).fill(''))
    setFeaturesB(Array(count).fill(''))
    setFiles({
      motionA: null,
      motionB: null,
      videoA: null,
      videoB: null,
    })

    setResult(null)
    setError('')
  }

  function updateFeature(setter, values, index, value) {
    const updated = [...values]
    updated[index] = value
    setter(updated)
  }

  function handleFileChange(key, file, extension) {
    setError('')
    setResult(null)

    if (!file) {
      setFiles((previous) => ({ ...previous, [key]: null }))
      return
    }

    if (!file.name.toLowerCase().endsWith(extension)) {
      setError(`Please select a valid ${extension} file.`)
      return
    }

    if (file.size > MAX_FILE_SIZE) {
      setError('Each file must be 100 MB or smaller.')
      return
    }

    if (file.size === 0) {
      setError('Empty files cannot be uploaded.')
      return
    }

    setFiles((previous) => ({ ...previous, [key]: file }))
  }

  async function handleManualPredict(event) {
    event.preventDefault()
    setError('')
    setResult(null)

    const a = featuresA.map(Number)
    const b = featuresB.map(Number)

    if (
      featuresA.some((value) => value.trim() === '') ||
      featuresB.some((value) => value.trim() === '') ||
      [...a, ...b].some((value) => !Number.isFinite(value))
    ) {
      setError('Enter a valid finite number for every feature.')
      return
    }

    setLoading(true)

    try {
      const prediction = await predictMotionPreference({
        model,
        features_a: a,
        features_b: b,
      })

      setResult(prediction)
    } catch (err) {
      setError(err.message || 'Prediction request failed.')
    } finally {
      setLoading(false)
    }
  }

  async function handleUploadPredict(event) {
    event.preventDefault()
    setError('')
    setResult(null)

    if (!files.motionA || !files.motionB) {
      setError('Upload both SMPL motion files before continuing.')
      return
    }

    if (
      model === 'fusion' &&
      (!files.videoA || !files.videoB)
    ) {
      setError('Fusion requires both matching MP4 video files.')
      return
    }

    setLoading(true)

    try {
      const prediction = await predictMotionPreferenceFromFiles({
        model,
        motionA: files.motionA,
        motionB: files.motionB,
        videoA: files.videoA,
        videoB: files.videoB,
      })

      setResult(prediction)
    } catch (err) {
      setError(err.message || 'Automated prediction failed.')
    } finally {
      setLoading(false)
    }
  }

  function renderFileInput(label, file, onChange, extension, description) {
    return (
      <div className="upload-field">
        <label className="upload-label">{label}</label>

        <label className="upload-dropzone">
          <input
            type="file"
            accept={extension}
            onChange={(event) =>
              onChange(event.target.files?.[0] || null)
            }
          />

          <span className="upload-icon">↑</span>

          <strong>
            {file ? file.name : 'Choose a file'}
          </strong>

          <span>
            {file
              ? `${(file.size / (1024 * 1024)).toFixed(2)} MB`
              : description}
          </span>
        </label>

        {file && (
          <button
            type="button"
            className="remove-file-button"
            onClick={() => onChange(null)}
          >
            Remove file
          </button>
        )}
      </div>
    )
  }

  function renderFeatureInputs(label, values, setter) {
    return (
      <div className="feature-panel">
        <div className="feature-panel-heading">
          <h3>{label}</h3>
          <span>{featureNames.length} FEATURES</span>
        </div>

        {featureNames.map((feature, index) => (
          <label className="feature-field" key={feature}>
            <span>
              {String(index + 1).padStart(2, '0')} · {feature}
            </span>

            <input
              type="number"
              step="any"
              value={values[index]}
              onChange={(event) =>
                updateFeature(setter, values, index, event.target.value)
              }
              placeholder="Enter value"
              required
            />
          </label>
        ))}
      </div>
    )
  }

  function renderResult() {
    if (!result) return null

    return (
      <section className="prediction-result">
        <div className="eyebrow">INFERENCE RESULT</div>

        <h2>Motion {result.predicted_preference} is preferred</h2>

        <div className="probability-grid">
          <div>
            <span>Motion A probability</span>
            <strong>{(result.probability_A * 100).toFixed(2)}%</strong>
          </div>

          <div>
            <span>Motion B probability</span>
            <strong>{(result.probability_B * 100).toFixed(2)}%</strong>
          </div>
        </div>

        <div className="result-model">
          Model: {result.model_name} · Logit: {result.logit.toFixed(5)}
        </div>

        <div className="contribution-heading">
          <h3>Feature contributions</h3>
          <span>Model-level explanation</span>
        </div>

        <div className="contribution-list">
          {result.feature_contributions.map((item) => (
            <div className="contribution-row" key={item.feature}>
              <span>{item.feature}</span>
              <strong>{item.contribution.toFixed(5)}</strong>

              <span
                className={`direction direction-${item.direction.toLowerCase()}`}
              >
                {item.direction.replace('_', ' ')}
              </span>
            </div>
          ))}
        </div>
      </section>
    )
  }

  return (
    <section className="comparison-page">
      <div className="comparison-intro">
        <div>
          <div className="eyebrow">PREFERENCE INFERENCE</div>

          <h2>Compare two motions</h2>

          <p>
            Compare two human motions using automated feature extraction
            or manually supplied feature representations.
          </p>
        </div>

        <div className="model-selector">
          <label htmlFor="model-select">INFERENCE MODEL</label>

          <select
            id="model-select"
            value={model}
            onChange={(event) => changeModel(event.target.value)}
          >
            <option value="kinematic">
              Kinematic Preference · 9 features
            </option>

            <option value="fusion">
              Fusion Reconstruction · 18 features
            </option>
          </select>
        </div>
      </div>

      <div className="comparison-mode-selector">
        <button
          type="button"
          className={mode === 'upload' ? 'mode-button active' : 'mode-button'}
          onClick={() => {
            setMode('upload')
            setError('')
            setResult(null)
          }}
        >
          Automated upload
        </button>

        <button
          type="button"
          className={mode === 'manual' ? 'mode-button active' : 'mode-button'}
          onClick={() => {
            setMode('manual')
            setError('')
            setResult(null)
          }}
        >
          Manual features
        </button>
      </div>

      {mode === 'upload' ? (
        <form onSubmit={handleUploadPredict}>
          <div className="upload-notice">
            <strong>Automated feature extraction</strong>

            <p>
              Upload the SMPL motion sequences for both candidates.
              {model === 'fusion'
                ? ' Fusion additionally requires the corresponding rendered MP4 videos.'
                : ' The Kinematic model only requires SMPL motion files.'}
            </p>

            <span>Maximum file size: 100 MB per file.</span>
          </div>

          <div className="upload-grid">
            <div className="upload-panel">
              <div className="feature-panel-heading">
                <h3>Motion A</h3>
                <span>INPUT FILES</span>
              </div>

              {renderFileInput(
                'SMPL motion sequence',
                files.motionA,
                (file) => handleFileChange('motionA', file, '.npy'),
                '.npy',
                'NumPy motion sequence (.npy)'
              )}

              {model === 'fusion' &&
                renderFileInput(
                  'Rendered video',
                  files.videoA,
                  (file) => handleFileChange('videoA', file, '.mp4'),
                  '.mp4',
                  'Matching video (.mp4)'
                )}
            </div>

            <div className="upload-panel">
              <div className="feature-panel-heading">
                <h3>Motion B</h3>
                <span>INPUT FILES</span>
              </div>

              {renderFileInput(
                'SMPL motion sequence',
                files.motionB,
                (file) => handleFileChange('motionB', file, '.npy'),
                '.npy',
                'NumPy motion sequence (.npy)'
              )}

              {model === 'fusion' &&
                renderFileInput(
                  'Rendered video',
                  files.videoB,
                  (file) => handleFileChange('videoB', file, '.mp4'),
                  '.mp4',
                  'Matching video (.mp4)'
                )}
            </div>
          </div>

          <div className="upload-integrity-note">
            Ensure each uploaded video corresponds to its respective SMPL
            motion sequence.
          </div>

          {error && <div className="comparison-error">{error}</div>}

          <div className="comparison-actions">
            <span>
              {model === 'kinematic'
                ? '2 SMPL files required'
                : '2 SMPL files + 2 matching MP4 videos required'}
            </span>

            <button
              className="primary-button"
              type="submit"
              disabled={loading}
            >
              {loading ? 'Extracting and evaluating...' : 'Evaluate motion preference'}
            </button>
          </div>
        </form>
      ) : (
        <form onSubmit={handleManualPredict}>
          <div className="feature-grid">
            {renderFeatureInputs('Motion A', featuresA, setFeaturesA)}
            {renderFeatureInputs('Motion B', featuresB, setFeaturesB)}
          </div>

          {error && <div className="comparison-error">{error}</div>}

          <div className="comparison-actions">
            <span>All feature values are required.</span>

            <button
              className="primary-button"
              type="submit"
              disabled={loading}
            >
              {loading ? 'Evaluating...' : 'Evaluate motion preference'}
            </button>
          </div>
        </form>
      )}

      {renderResult()}
    </section>
  )
}

export default MotionComparison
