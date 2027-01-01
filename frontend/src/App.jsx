
import { useEffect, useState } from 'react'
import './App.css'
import MotionComparison from './MotionComparison'
import About from './About'
import { checkBackendHealth } from './services/api'

function App() {
  const [activePage, setActivePage] = useState('Overview')
  const [backendStatus, setBackendStatus] = useState('checking')

  useEffect(() => {
    let isMounted = true

    async function verifyBackend() {
      try {
        const health = await checkBackendHealth()

        if (isMounted) {
          setBackendStatus(
            health?.status === 'healthy' ? 'online' : 'offline'
          )
        }
      } catch {
        if (isMounted) setBackendStatus('offline')
      }
    }

    verifyBackend()

    return () => {
      isMounted = false
    }
  }, [])

  const navigation = [
    { label: 'Overview', icon: 'O' },
    { label: 'Motion Comparison', icon: '↔' },
    { label: 'About', icon: 'i' },
  ]

  function navigateTo(page) {
    setActivePage(page)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">M</div>
          <div>
            <div className="brand-name">MotionJudge</div>
            <div className="brand-caption">RESEARCH PLATFORM</div>
          </div>
        </div>

        <div className="nav-section">
          <span className="nav-heading">WORKSPACE</span>

          {navigation.map((item) => (
            <button
              key={item.label}
              className={`nav-item ${
                activePage === item.label ? 'active' : ''
              }`}
              onClick={() => navigateTo(item.label)}
            >
              <span className="nav-icon">{item.icon}</span>
              {item.label}
            </button>
          ))}
        </div>

        <div className="sidebar-bottom">
          <div className="sidebar-divider" />
          <div className="project-label">PROJECT</div>
          <div className="project-name">
            Motion Preference Intelligence
          </div>
          <div className="project-version">
            Version 1.0 · Research build
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">
            Workspace <span>/</span> {activePage}
          </div>

          <div className="topbar-right">
            <span className="environment-label">
              RESEARCH ENVIRONMENT
            </span>
            <div className="profile-avatar">MJ</div>
          </div>
        </header>

        <nav className="mobile-nav" aria-label="Main navigation">
          {navigation.map((item) => (
            <button
              key={item.label}
              className={`mobile-nav-item ${
                activePage === item.label ? 'active' : ''
              }`}
              onClick={() => navigateTo(item.label)}
            >
              <span>{item.icon}</span>
              {item.label === 'Motion Comparison' ? 'Compare' : item.label}
            </button>
          ))}
        </nav>

        <div className="page-content">
          {activePage === 'Motion Comparison' ? (
            <MotionComparison />
          ) : activePage === 'About' ? (
            <About />
          ) : (
            <>
              <section className="welcome-section">
                <div>
                  <div className="eyebrow">
                    MOTION INTELLIGENCE PLATFORM
                  </div>
                  <h1>Overview</h1>
                  <p className="welcome-description">
                    An explainable framework for evaluating human motion preferences.
                  </p>
                </div>
                <div className="date-label">MOTIONJUDGE · V1.0</div>
              </section>

              <section className="overview-grid">
                <article className="metric-card">
                  <div className="metric-label">AVAILABLE MODELS</div>
                  <div className="metric-value">02</div>
                  <div className="metric-note">
                    Kinematic and multimodal fusion
                  </div>
                </article>

                <article className="metric-card">
                  <div className="metric-label">KINEMATIC FEATURES</div>
                  <div className="metric-value">09</div>
                  <div className="metric-note">
                    Motion-level feature inputs
                  </div>
                </article>

                <article className="metric-card">
                  <div className="metric-label">FUSION FEATURES</div>
                  <div className="metric-value">18</div>
                  <div className="metric-note">
                    Visual and articulation features
                  </div>
                </article>

                <article className="metric-card">
                  <div className="metric-label">BACKEND STATUS</div>
                  <div className="metric-status">
                    <span
                      className={`status-dot ${
                        backendStatus === 'offline'
                          ? 'status-offline'
                          : ''
                      }`}
                    />
                    {backendStatus === 'checking'
                      ? 'Checking...'
                      : backendStatus === 'online'
                        ? 'Online'
                        : 'Offline'}
                  </div>

                  <div className="metric-note">
                    {backendStatus === 'online'
                      ? 'FastAPI service responding'
                      : backendStatus === 'checking'
                        ? 'Checking backend availability'
                        : 'Backend unavailable'}
                  </div>
                </article>
              </section>

              <section className="section-block">
                <div className="section-heading">
                  <div>
                    <div className="eyebrow">MODEL REGISTRY</div>
                    <h2>Inference models</h2>
                    <p>
                      Available preference models integrated into the platform.
                    </p>
                  </div>
                  <span className="section-count">02 MODELS</span>
                </div>

                <div className="model-grid">
                  <article className="model-card">
                    <div className="model-card-top">
                      <div className="model-symbol">K</div>
                      <span className="model-tag">BASELINE</span>
                    </div>
                    <h3>Kinematic Preference</h3>
                    <p>
                      Evaluates motion preference using kinematic and temporal
                      movement characteristics.
                    </p>
                    <div className="model-meta">
                      <span>FEATURE DIMENSION</span>
                      <strong>09</strong>
                    </div>
                    <div className="model-footer">
                      <span>
                        <span className="status-dot" /> Model loaded
                      </span>
                      <span className="model-arrow">&gt;</span>
                    </div>
                  </article>

                  <article className="model-card">
                    <div className="model-card-top">
                      <div className="model-symbol fusion-symbol">F</div>
                      <span className="model-tag">MULTIMODAL</span>
                    </div>
                    <h3>Fusion Reconstruction</h3>
                    <p>
                      Combines visual motion characteristics with articulation
                      features for preference inference.
                    </p>
                    <div className="model-meta">
                      <span>FEATURE DIMENSION</span>
                      <strong>18</strong>
                    </div>
                    <div className="model-footer">
                      <span>
                        <span className="status-dot" /> Model loaded
                      </span>
                      <span className="model-arrow">&gt;</span>
                    </div>
                  </article>
                </div>
              </section>

              <section className="workspace-card">
                <div className="workspace-copy">
                  <div className="eyebrow">ANALYSIS WORKSPACE</div>
                  <h2>Compare motion preferences</h2>
                  <p>
                    Evaluate two motion feature representations, generate a
                    preference prediction and inspect the model's explanation.
                  </p>
                  <button
                    className="primary-button"
                    onClick={() => navigateTo('Motion Comparison')}
                  >
                    Open comparison workspace <span>&gt;</span>
                  </button>
                </div>

                <div className="comparison-illustration" aria-hidden="true">
                  <div className="motion-box">
                    <span>MOTION A</span>
                    <div className="motion-line line-a" />
                  </div>
                  <div className="comparison-arrow">&lt;-&gt;</div>
                  <div className="motion-box">
                    <span>MOTION B</span>
                    <div className="motion-line line-b" />
                  </div>
                </div>
              </section>
            </>
          )}
          <footer className="page-footer">
            <div className="footer-brand">
              <div className="footer-brand-heading">
                <span className="footer-brand-mark">M</span>
                <strong>MotionJudge</strong>
              </div>
              <p>Explainable Motion Preference Intelligence</p>
              <span>Research platform · Version 1.0</span>
            </div>

            <div className="footer-navigation">
              <span className="footer-heading">EXPLORE</span>
              <button onClick={() => navigateTo('Overview')}>
                Overview
              </button>
              <button onClick={() => navigateTo('Motion Comparison')}>
                Motion Comparison
              </button>
              <button onClick={() => navigateTo('About')}>
                About MotionJudge
              </button>
            </div>

            <div className="footer-bottom">
              <span>© 2027 MotionJudge. Research build.</span>
              <span>Built for explainable motion intelligence.</span>
            </div>
          </footer>
        </div>
      </main>
    </div>
  )
}

export default App
