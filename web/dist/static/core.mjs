export function latestGate() {
  let version = 0;
  return { next: () => ++version, current: token => token === version };
}

export function chartSeries(rows, key, multiplier = 1) {
  return rows.map(row => ({ epoch: row.epoch, value: typeof row[key] === 'number' && Number.isFinite(row[key]) ? row[key] * multiplier : null }));
}

export function bestValidation(rows) {
  return rows.filter(row => Number.isFinite(row.val_wer)).reduce((best, row) => !best || row.val_wer < best.val_wer ? row : best, null);
}

export function previewIndexAt(indices, frame) {
  let low = 0, high = indices.length - 1;
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    if (indices[mid] <= frame) low = mid; else high = mid - 1;
  }
  return low;
}

export function readableError(body, status) {
  return typeof body?.error?.message === 'string' ? body.error.message : `Yêu cầu chưa hoàn tất (HTTP ${status}).`;
}

export const number = value => typeof value === 'number' && Number.isFinite(value) ? new Intl.NumberFormat('vi-VN', { maximumFractionDigits: 2 }).format(value) : '—';
export const percent = value => typeof value === 'number' && Number.isFinite(value) ? `${number(value * 100)}%` : '—';
export const date = value => value ? new Intl.DateTimeFormat('vi-VN', { dateStyle: 'short', timeStyle: 'short' }).format(new Date(value)) : '—';
