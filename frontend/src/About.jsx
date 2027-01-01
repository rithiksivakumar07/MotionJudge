
function About() {
  return (
    <section className="about-page">
      <div className="about-hero">
        <div className="eyebrow">ABOUT THE PROJECT</div>
        <h1>Understanding human motion through intelligent evaluation.</h1>
        <p>
          MotionJudge is an explainable human-motion preference
          evaluation platform that compares two motion candidates
          using machine learning models and feature-level analysis.
        </p>
        <span className="about-version">MOTIONJUDGE · VERSION 1.0</span>
      </div>

      <section className="about-section">
        <div className="eyebrow">PROJECT OVERVIEW</div>
        <h2>What is MotionJudge?</h2>
        <p>
          MotionJudge explores how machine learning can evaluate
          relative preferences between human motion sequences.
          Given two motion candidates, the platform estimates
          which candidate is preferred by its trained model.
        </p>
        <p>
          The system provides both manually supplied feature
          representations and automated feature extraction from
          uploaded motion data. It also presents feature
          contributions to help users inspect the prediction.
        </p>
      </section>

      <section className="about-section">
        <div className="eyebrow">MODEL ARCHITECTURE</div>
        <h2>Two inference approaches</h2>

        <div className="about-model-grid">
          <article className="about-model-card">
            <div className="about-model-icon">K</div>
            <span className="model-tag">09 FEATURES</span>
            <h3>Kinematic Preference</h3>
            <p>
              Evaluates motion using kinematic and temporal
              characteristics extracted from SMPL motion sequences.
            </p>
          </article>

          <article className="about-model-card">
            <div className="about-model-icon fusion-about-icon">F</div>
            <span className="model-tag">18 FEATURES</span>
            <h3>Fusion Reconstruction</h3>
            <p>
              Combines visual motion characteristics and
              articulation-related features for preference inference.
              It requires corresponding SMPL sequences and rendered
              videos in automated mode.
            </p>
          </article>
        </div>
      </section>

      <section className="about-section">
        <div className="eyebrow">USER GUIDE</div>
        <h2>How to use MotionJudge</h2>
        <p>
          Follow these steps to generate and understand a
          motion preference prediction.
        </p>

        <div className="about-steps">
          <article className="about-step">
            <span>01</span>
            <div>
              <h3>Open Motion Comparison</h3>
              <p>
                Navigate to the comparison workspace from the
                main navigation.
              </p>
            </div>
          </article>

          <article className="about-step">
            <span>02</span>
            <div>
              <h3>Select an inference model</h3>
              <p>
                Choose Kinematic Preference or Fusion Reconstruction
                depending on the available input data.
              </p>
            </div>
          </article>

          <article className="about-step">
            <span>03</span>
            <div>
              <h3>Choose an input method</h3>
              <p>
                Automated upload extracts features from motion files.
                Manual features allow you to enter the model inputs
                directly.
              </p>
            </div>
          </article>

          <article className="about-step">
            <span>04</span>
            <div>
              <h3>Provide Motion A and Motion B</h3>
              <p>
                For Kinematic automated inference, upload two SMPL
                NumPy files. For Fusion, also upload the matching
                MP4 video for each motion.
              </p>
            </div>
          </article>

          <article className="about-step">
            <span>05</span>
            <div>
              <h3>Evaluate motion preference</h3>
              <p>
                Submit the inputs to generate a model prediction
                and the corresponding preference probabilities.
              </p>
            </div>
          </article>

          <article className="about-step">
            <span>06</span>
            <div>
              <h3>Inspect the explanation</h3>
              <p>
                Review the feature contributions to understand
                which input features support or oppose the
                predicted preference.
              </p>
            </div>
          </article>
        </div>
      </section>

      <section className="about-note">
        <div className="eyebrow">RESEARCH NOTE</div>
        <h2>Interpreting the results</h2>
        <p>
          MotionJudge produces relative preference predictions
          based on its trained models. These outputs should not
          be interpreted as objective measures of human-motion
          quality or universal human preferences.
        </p>
        <p>
          Feature contributions provide model-level explanations
          and should be interpreted in the context of the
          corresponding model and input representation.
        </p>
      </section>
    </section>
  )
}

export default About
