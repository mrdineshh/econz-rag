/**
 * src/components/EmptyState.jsx
 * Welcome screen: a short greeting and four starting points. Wording lives in lib/uiText.js.
 */

import { Fragment } from 'react';
import { WELCOME } from '../lib/uiText.js';
import { Icon } from './Icon.jsx';
import { BrandMark } from './Brand.jsx';
import { BRAND } from '../lib/brand.js';

export function EmptyState({ onSelectPrompt }) {
  return (
    <div className="empty-state" role="region" aria-label="Welcome screen">
      <BrandMark className="empty-state-mark" />

      <h1 className="empty-state-heading">
        {WELCOME.heading.split(BRAND.name).map((part, i) => (
          <Fragment key={part}>{i > 0 && <span className="brand-word">{BRAND.name}</span>}{part}</Fragment>
        ))}
      </h1>
      <p className="empty-state-subheading">{WELCOME.subheading}</p>

      <div className="empty-state-grid" role="list">
        {WELCOME.cards.map((card) => (
          <button
            key={card.id}
            id={card.id}
            type="button"
            className="action-card"
            onClick={() => onSelectPrompt(card.prompt)}
            role="listitem"
          >
            <span className="action-card-icon" aria-hidden="true"><Icon name={card.icon} size={20} /></span>
            <span className="action-card-body">
              <span className="action-card-category">{card.category}</span>
              <span className="action-card-title">{card.title}</span>
              <span className="action-card-desc">{card.desc}</span>
            </span>
          </button>
        ))}
      </div>
    </div>
  );
}

export default EmptyState;
