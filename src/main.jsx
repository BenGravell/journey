import { useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Theme } from '@astryxdesign/core/theme';
import { Button } from '@astryxdesign/core/Button';
import { themes, defaultThemeSlug } from './themes/instrument-theme';
import Journey from 'journey/viewer';
import '@astryxdesign/core/reset.css';
import '@astryxdesign/core/astryx.css';
import './viewer.css';
import './app.css';

function App() {
  const [playing, setPlaying] = useState(true);
  const [guide, setGuide] = useState(false);
  const [run, setRun] = useState(0);
  return (
    <Theme theme={themes[defaultThemeSlug]} mode="light">
      <article className="journey">
        <header className="journey-toolbar">
          <h1>Journey</h1>
          <Button label={playing ? 'Pause' : 'Play'} onClick={() => setPlaying(!playing)} />
          <Button label="Restart" onClick={() => setRun(run + 1)} />
          <Button label="Guide" onClick={() => setGuide(true)} />
        </header>
        <Journey
          key={run}
          running={playing && !guide}
          guideTitle={guide ? 'Driving in Stockholm' : null}
          onCloseGuide={() => setGuide(false)}
        />
      </article>
    </Theme>
  );
}

createRoot(document.getElementById('root')).render(<App />);
