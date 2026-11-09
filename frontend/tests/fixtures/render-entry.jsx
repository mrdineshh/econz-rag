// Bundled by tests/components.test.js and rendered with react-dom/server.
import { renderToStaticMarkup } from 'react-dom/server';
import { Turn } from '../../src/components/Turn.jsx';
import { MarkdownRenderer } from '../../src/components/MarkdownRenderer.jsx';
import { PitchCard } from '../../src/components/cards/PitchCard.jsx';
import { RevisableDeliverable } from '../../src/components/cards/RevisableDeliverable.jsx';
import { TopBar } from '../../src/components/TopBar.jsx';
import { Composer } from '../../src/components/Composer.jsx';
import { isSubmitKey } from '../../src/lib/keys.js';
import { Sidebar } from '../../src/components/Sidebar.jsx';
import { ProfilePanel } from '../../src/components/ProfilePanel.jsx';
import { EmptyState } from '../../src/components/EmptyState.jsx';
import { AuthGate } from '../../src/components/AuthGate.jsx';

export function html(node) {
  return renderToStaticMarkup(node);
}

export { Turn, MarkdownRenderer, PitchCard, RevisableDeliverable, TopBar, Composer, isSubmitKey, Sidebar, ProfilePanel, EmptyState, AuthGate };
