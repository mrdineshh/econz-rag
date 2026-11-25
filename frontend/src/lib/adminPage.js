/**
 * src/lib/adminPage.js
 * Search and filter for the administrator's two list pages (use case requests, bug reports). Pure functions, so they can be tested.
 */

/** Every word of the query appears somewhere in the fields (any case). An empty query matches everything. */
export function matchesSearch(query, ...fields) {
  const words = String(query || '').toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return true;
  const hay = fields.map((f) => String(f ?? '')).join(' ').toLowerCase();
  return words.every((w) => hay.includes(w));
}

/** What the person was told: the filter on the requests page. */
export const REQUEST_TYPES = [
  ['all', 'All types'], ['declined', 'Told to contact the administrator'], ['ideas', 'Given ideas'], ['feedback', 'Rated an answer not useful'],
  ['proposed', 'Sent material to the team'], ['no_match', 'Nothing matched'],
];

export function filterRequests(items = [], query = '', type = 'all') {
  return items.filter((i) => (type === 'all' || i.outcome === type)
    && matchesSearch(query, i.request, i.user_name, i.user_email, i.material_brief, i.material_names, i.admin_note));
}

export const BUG_FILTERS = [['all', 'All reports'], ['shots', 'With screenshots'], ['noshots', 'Without screenshots']];

/** Bug reports have no title: the search looks in the number ("12" or "#12"), the description, the reporter and the last question. */
export function filterBugs(items = [], query = '', kind = 'all') {
  return items.filter((b) => {
    const shots = (b.images || []).length;
    if (kind === 'shots' && !shots) return false;
    if (kind === 'noshots' && shots) return false;
    return matchesSearch(query, `#${b.id}`, b.id, b.description, b.user_email, b.context?.last_query);
  });
}
