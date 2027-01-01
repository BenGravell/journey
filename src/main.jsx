import { replayFrames } from './episode.js';
import { useRef, useState } from 'react';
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
  const input = useRef(null);
  const [playbackLog, setLog] = useState(null);
  const [error, setError] = useState('');
  const [ended, setEnded] = useState(false);

  function restart(log) {
    setError('');
    setEnded(false);
    setLog(log);
    setPlaying(true);
    setRun((value) => value + 1);
  }

  async function load(event) {
    const file = event.target.files[0];
    if (!file) return;
    event.target.value = '';
    try {
      const recording = JSON.parse(await file.text());
      const first = replayFrames(recording).next().value;
      restart({ recording, first, onEnd: () => setEnded(true) });
    } catch {
      setError('Cannot open this Journey recording. Choose a compatible episode JSON file.');
    }
  }

  return (
    <Theme theme={themes[defaultThemeSlug]} mode="light">
      <article className="journey">
        <header className="journey-toolbar">
          <h1>Journey</h1>
          <Button
            isDisabled={ended}
            label={playing && !ended ? 'Pause' : 'Play'}
            onClick={() => setPlaying(!playing)}
          />
          <Button label="Restart" onClick={() => restart(playbackLog)} />
          <Button label="Guide" onClick={() => setGuide(true)} />
          <input ref={input} hidden type="file" accept=".json,application/json" onChange={load} />
          <Button label="Open replay" onClick={() => input.current.click()} />
          {playbackLog && <Button label="Live drive" onClick={() => restart(null)} />}
          {error && <small role="alert">{error}</small>}
        </header>
        <Journey
          key={run}
          playbackLog={playbackLog}
          running={playing && !guide}
          guideTitle={guide ? 'Driving in Stockholm' : null}
          onCloseGuide={() => setGuide(false)}
        />
      </article>
    </Theme>
  );
}

createRoot(document.getElementById('root')).render(<App />);
