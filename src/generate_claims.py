"""Deterministic synthetic data. No real claims or personal identifiers."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Each category has six training, two held-out, and two scoring template families.
TEMPLATES = {
'rear_end': [
'The insured struck the rear of a stopped {other} in traffic.', 'Driver could not stop before hitting the vehicle ahead near {place}.', 'Front of the truck contacted the back of a {other}.', 'Following traffic slowed suddenly and the truck rear-ended a {other}.', 'A queue formed and the insured bumped the preceding vehicle.', 'The truck followed too closely and hit a {other} from behind.',
'Traffic backed up near {place}; impact was to the back bumper of the lead {other}.', 'The insured braked late and collided with the tail of the vehicle in front.',
'A {other} was stationary ahead when the commercial unit made contact with its rear.', 'Stop-and-go congestion ended with damage to the leading vehicle’s rear.'],
'lane_change': [
'The insured changed lanes and sideswiped a {other}.', 'While merging near {place}, the truck contacted a vehicle in the adjacent lane.', 'Driver moved left without clearing the blind spot and struck a {other}.', 'A lane change resulted in side-panel damage to a neighboring {other}.', 'Truck drifted across the lane marking and scraped another vehicle.', 'During a merge, the trailer brushed a {other} traveling alongside.',
'The insured attempted to enter the next traffic lane and made lateral contact with a {other}.', 'Two vehicles traveling side by side collided as the truck moved across the divider.',
'While moving into another lane, the commercial unit clipped the side of a passing {other}.', 'The truck shifted laterally near {place} and its flank hit an adjacent vehicle.'],
'intersection': [
'The truck entered an intersection against a red light and hit a {other}.', 'Driver failed to yield at a stop sign and struck a {other}.', 'A left turn across oncoming traffic caused a collision at {place}.', 'The insured collided with cross traffic at a junction.', 'Truck proceeded through a signalized crossing and hit a {other}.', 'At a four-way stop, the insured moved before another vehicle cleared.',
'At the crossroads near {place}, a {other} traveling across the truck’s path was struck.', 'The truck turned across an opposing lane at a traffic signal and collided with a {other}.',
'A right-of-way dispute at a road junction led to impact with a crossing {other}.', 'The commercial unit entered a crossing before perpendicular traffic had cleared.'],
'backing': [
'The insured reversed into a parked {other} at a loading area.', 'Driver backed toward a dock and hit a {other}.', 'While backing out of a parking space, the truck contacted a stationary vehicle.', 'The truck reversed without a spotter and struck a bollard near {place}.', 'Rearward movement during a delivery damaged a parked {other}.', 'The driver backed the trailer into a fixed object at the depot.',
'While maneuvering backward at {place}, the trailer contacted a parked {other}.', 'The commercial vehicle was moving in reverse when its rear corner hit an obstruction.',
'A reverse parking maneuver ended with the truck hitting a stationary {other}.', 'The unit moved backward toward the loading bay and damaged a fixed barrier.'],
'rollover': [
'The truck overturned while negotiating a curve near {place}.', 'The trailer tipped onto its side after the driver lost control.', 'The insured rolled over on a highway exit ramp.', 'The truck fell onto its side after a sharp steering maneuver.', 'A shifting load caused the trailer to overturn near {place}.', 'The vehicle rolled onto its roof following a loss of control.',
'The commercial unit tipped over on a bend and came to rest on its side.', 'The trailer lost stability on an exit curve and overturned.',
'The truck leaned during a turn and ended up resting on its side.', 'Loss of stability near {place} caused the commercial vehicle to roll over.']}
CATEGORIES = list(TEMPLATES)
PROBS = [.32,.24,.19,.18,.07]
BASE = dict(zip(CATEGORIES,[23000,16000,32000,7000,58000]))
INJURY = dict(zip(CATEGORIES,[.28,.12,.33,.04,.39]))

def generate(n=10000, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        cat = rng.choice(CATEGORIES,p=PROBS)
        # 64% train, 16% held-out, 20% operational scoring, disjoint families.
        split = rng.choice(['train','holdout','scoring'],p=[.64,.16,.20])
        fam = int(rng.choice({'train':range(6),'holdout':range(6,8),'scoring':range(8,10)}[split]))
        text = TEMPLATES[cat][fam].format(other=rng.choice(['sedan','SUV','pickup','van']),place=rng.choice(['a depot','an industrial park','a highway ramp','a delivery site']))
        injury = bool(rng.random()<INJURY[cat])
        # Some intake narratives are deliberately incomplete/ambiguous.
        if rng.random()<.11:
            text = rng.choice(['Collision reported; circumstances pending investigation.','Vehicle damage reported during commercial operations; details unavailable.','Incident reported by dispatch; initial account is incomplete.'])
        detail = rng.choice(['Driver reported neck pain.','A passenger reported an injury.','Medical attention was requested.']) if injury else rng.choice(['No injuries reported.','No medical treatment requested.','Injury status not documented.'])
        if rng.random()<.12: detail = 'Further information is pending.'
        narrative = f'{text} {detail} {rng.choice(["Police report pending.","Photos requested.","Adjuster review pending.","Initial notice received."])}'
        loss = round(float(rng.lognormal(np.log(BASE[cat]*(1.6 if injury else 1)),.75)),2)
        status = rng.choice(['open','closed'],p=[.38,.62])
        paid = loss if status=='closed' else round(loss*float(rng.uniform(.1,.8)),2)
        rows.append(dict(claim_id=f'CLM-{i+1:06}',loss_date=(pd.Timestamp('2025-01-01')+pd.Timedelta(days=int(rng.integers(0,365)))).date().isoformat(),vehicle_type=rng.choice(['tractor_trailer','box_truck','delivery_van']),claim_status=status,paid_loss=paid,outstanding_reserve=round(loss-paid,2),incurred_loss=loss,narrative=narrative,accident_type=cat if split!='scoring' else None,template_family=f'{cat}_{fam}' if split!='scoring' else None,split=split))
    return pd.DataFrame(rows)

if __name__=='__main__':
    (ROOT/'data').mkdir(exist_ok=True)
    df=generate(); df.to_csv(ROOT/'data/claims_raw.csv',index=False)
    print(df.groupby('split').size().to_string())
