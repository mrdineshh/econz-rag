/**
 * src/components/cards/CompanyContextCard.jsx
 */
import { Icon } from '../Icon.jsx';

export function CompanyContextCard({ context }) {
  if (!context) return null;
  const { client_name, company_name, enrichment_lines = [] } = context;
  if (!client_name && !company_name && enrichment_lines.length === 0) return null;

  const hasWeb = enrichment_lines.some((l) => l.source === '[web]');
  const hasUser = enrichment_lines.some((l) => l.source === '[user-provided]') || !!context.company_description;

  return (
    <div className="company-context-card">
      <div className="company-context-header">
        <div className="company-context-label"><Icon name="building" /> Company Context</div>
        <div className="provenance-badges">
          {hasUser && <span className="provenance-badge user-provided">[user-provided]</span>}
          {hasWeb && <span className="provenance-badge web">[web]</span>}
        </div>
      </div>

      {(client_name || company_name) && (
        <div className="company-context-name">
          {client_name && <span>{client_name}</span>}
          {client_name && company_name && <span style={{ color: 'var(--text-muted)', margin: '0 6px' }}>·</span>}
          {company_name && <span>{company_name}</span>}
        </div>
      )}

      {enrichment_lines.length > 0 && (
        <div className="company-context-lines">
          {enrichment_lines.map((item, i) => (
            <div key={i} className="company-context-line">
              <span className={`company-context-line-badge ${item.source === '[web]' ? 'web' : 'user'}`}>
                {item.source === '[web]' ? 'web' : 'you'}
              </span>
              <span>{item.text}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
