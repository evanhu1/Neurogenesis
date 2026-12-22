import { formatFloat, formatInteger, formatPercent, SectionLabel } from '../../presentation';
import type { OutcomeRates } from '../../types';
import { worldClient } from '../sim/api/worldClient';
import { useRead } from '../sim/hooks/useRead';
import { Sparkline, Stat, TabFrame, type TabProps } from './primitives';

export function ScorecardTab({ worldName, revision }: TabProps) {
  const read = useRead(worldName, worldClient.getScorecard, { revision });
  const card = read.data;
  if (!card) {
    return <TabFrame state={read} />;
  }
  const { counts, window_start_tick: start, window_end_tick: end, granular } = card;
  const intervals = granular.intervals;
  if (!intervals.length) {
    return <p className="p-4 text-xs text-ink/65">Advance the world to record its first outcomes.</p>;
  }
  const from = intervals.findIndex(m => m.tick > start) / intervals.length;
  const trend = (key: keyof OutcomeRates) => intervals.length > 1 && (
    <Sparkline values={intervals.map(row => row[key])} className="text-accent/70" highlightFrom={from} />
  );
  const meals = [
    ['Plants', 'plant_consumption_rate', counts.plant_meals],
    ['Direct prey', 'prey_consumption_rate', counts.prey_meals],
    ['Carrion', 'carrion_consumption_rate', counts.carrion_meals],
  ] as const;
  const ratios = [
    ['Attacked with prey in reach', 'attack_opportunity_rate', counts.attacks_in_reach,
      counts.prey_opportunities, 'No prey in reach'],
    ['Survived to age ' + card.survival_age, 'offspring_survival_rate', counts.survived,
      counts.survival_eligible, 'No births due for follow-up'],
  ] as const;
  return (
    <TabFrame state={read}>
      <div className="space-y-2">
        <div className="flex items-center justify-between">
          <SectionLabel>Outcomes</SectionLabel>
          <span className="font-mono text-[11px] text-ink/70">
            {start + 1 === end ? 'Turn ' + formatInteger(end) : 'Turns ' + formatInteger(start + 1) + '–' + formatInteger(end)}
          </span>
        </div>
        {(card.partial || card.scaled) && (
          <p className="text-[11px] text-clay">
            {card.partial && 'Partial history. '}{card.scaled && 'Scaled world.'}
          </p>
        )}
        <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-xs">
          <Stat label="Births" value={formatInteger(counts.births)} />
          <Stat label="Deaths" value={formatInteger(counts.deaths)} />
          <Stat label="Kills" value={formatInteger(counts.kills)} />
          <Stat label="Live descendants" value={formatInteger(card.living_descendants)} />
        </div>
      </div>
      <div className="space-y-2.5 border-t border-line pt-3">
        <SectionLabel>Meals per 1,000 organism turns</SectionLabel>
        <p className="text-[11px] text-ink/65">{formatInteger(counts.organism_turns)} organism turns observed</p>
        {meals.map(([label, key, count]) => (
          <div key={key}>
            <div className="flex items-baseline justify-between text-xs">
              <span>{label} <span className="text-[11px] text-ink/60">· {formatInteger(count)} meals</span></span>
              <span className="font-mono">{card[key] == null ? '—' : formatFloat(card[key] * 1000, 2)}</span>
            </div>
            {trend(key)}
          </div>
        ))}
      </div>
      <div className="space-y-3 border-t border-line pt-3">
        {ratios.map(([label, key, successes, total, empty]) => (
          <div key={key} className="space-y-0.5">
            <div className="flex items-baseline justify-between text-xs">
              <span>{label}</span>
              <span className="font-mono">{card[key] == null ? '—' : formatPercent(card[key])}</span>
            </div>
            <p className="text-[11px] text-ink/60">
              {total ? formatInteger(successes) + ' of ' + formatInteger(total) : empty}
            </p>
            {trend(key)}
          </div>
        ))}
        <p className="text-[11px] leading-4 text-ink/65">
          Each birth counts once, {card.survival_age} turns later.
          {intervals.length > 1 && ' Shading marks the intervals pooled above. Each full interval spans ' + formatInteger(granular.report_every) + ' turns.'}
        </p>
      </div>
    </TabFrame>
  );
}
