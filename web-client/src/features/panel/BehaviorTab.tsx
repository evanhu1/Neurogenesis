import type { OutcomeRates } from '../../types';
import { Facts, Section } from '../../ui/controls';
import { int, num, percent } from '../../ui/format';
import { TimeChart } from '../../ui/TimeChart';
import { worldClient } from '../sim/api/worldClient';
import { useRead } from '../sim/hooks/useRead';
import { ReadStatus, type ReadProps } from './read';

const perThousand = (v: number | null) => v == null ? '–' : num(v * 1000);

export function BehaviorTab({ worldName, revision, active }: ReadProps) {
  const read = useRead(active ? worldName : null, worldClient.getScorecard, { revision, retain: true });
  const card = read.data;
  if (!card || read.error) return <ReadStatus error={read.error} />;
  const { counts, granular: { intervals } } = card;
  if (!intervals.length) return <p className="text-mist">Run or advance the world to record its first outcomes.</p>;
  const turns = intervals.map(row => row.tick);
  const shadeFrom = intervals.findIndex(row => row.tick > card.window_start_tick);
  const chart = (title: string, key: keyof OutcomeRates, note: string, color: string, format: (v: number | null) => string) => (
    <TimeChart title={title} note={note} turns={turns} shadeFrom={shadeFrom} format={format} current={format(card[key])}
      series={[{ name: title, color, values: intervals.map(row => row[key]) }]} />
  );
  return (
    <div className="space-y-8">
      <p className="text-mist">
        Totals for turns {int(card.window_start_tick + 1)} to {int(card.window_end_tick)}{intervals.length > 1 && ', shaded in each chart'}.
        {card.partial && ' Part of this history is missing.'}
        {card.scaled && ' This world does not use the standard size.'}
      </p>
      <Section title="Meals" aside="per 1,000 organism turns">
        <div className="space-y-5">
          {chart('Plants', 'plant_consumption_rate', int(counts.plant_meals) + ' eaten', '#4fae6c', perThousand)}
          {chart('Live prey', 'prey_consumption_rate', int(counts.prey_meals) + ' eaten', '#d9743f', perThousand)}
          {chart('Remains', 'carrion_consumption_rate', int(counts.carrion_meals) + ' eaten', '#4f9fdb', perThousand)}
        </div>
      </Section>
      <Section title="Choices and survival">
        <div className="space-y-5">
          {chart('Attacks when prey is in reach', 'attack_opportunity_rate', '', '#d9743f', percent)}
          {chart(`Young that reach age ${card.survival_age}`, 'offspring_survival_rate', '', '#4f9fdb', percent)}
        </div>
      </Section>
      <Section title="Totals">
        <Facts rows={[
          ['Births', int(counts.births)],
          ['Deaths', int(counts.deaths)],
          ['Kills', int(counts.kills)],
          ['Living descendants of founders', int(card.living_descendants)],
        ]} />
      </Section>
    </div>
  );
}
