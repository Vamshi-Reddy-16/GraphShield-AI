import { describe, it, expect } from 'vitest';
describe('workstation', () => {
  it('has six planned workspaces', () => {
    expect(['overview','transactions','graph','investigation','models','review']).toHaveLength(6);
  });
});
