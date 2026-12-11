"""Deterministic synthetic checks; no camera or ROS needed."""
import numpy as np
from cascade_perception.utils.tracking_utils import Detection, HandTracker, OCCLUDED, LOST


def d(x, label='Unknown'):
    return Detection(np.array([x, .1, .3]), label, .99 if label != 'Unknown' else 0.)


def test_swapped_order():
    tr=HandTracker()
    a,_=tr.step([d(.3,'Left'),d(.6,'Right')],1.)
    l,r=a[0].id,a[1].id
    a,_=tr.step([d(.59,'Right'),d(.31,'Left')],1.033)
    assert [a[0].id,a[1].id]==[r,l]
    assert a[0].velocity_valid and a[1].velocity_valid


def test_occlusion_and_reacquisition():
    tr=HandTracker()
    a,_=tr.step([d(.3,'Left'),d(.6,'Right')],1.)
    l,r=a[0].id,a[1].id
    a,u=tr.step([d(.31,'Left')],1.033)
    assert len(a)==1 and a[0].id==l and u
    s={t.id:(state,pred) for t,state,pred,_ in tr.statuses(1.033)}
    assert s[r][0]==OCCLUDED and s[r][1] is not None
    a,u=tr.step([d(.6,'Right'),d(.32,'Left')],1.066)
    assert a[0].id==r and not a[0].velocity_valid and not u
    a,_=tr.step([d(.61,'Right'),d(.33,'Left')],1.099)
    assert a[0].velocity_valid


def test_loss_is_not_clearance():
    tr=HandTracker(lost_timeout=.30)
    a,_=tr.step([d(.3)],1.)
    tid=a[0].id
    tr.step([],1.1)
    a,u=tr.step([],1.4)
    assert not a and u and tr.unresolved_loss
    assert any(t.id==tid and state==LOST and pred is None for t,state,pred,_ in tr.statuses(1.4))
    a,_=tr.step([d(.3)],1.45)
    assert a[0].id != tid and not a[0].velocity_valid


def test_ambiguous_detection_no_id():
    tr=HandTracker()
    tr.step([d(.3),d(.4)],1.)
    a,u=tr.step([d(.35)],1.033)
    assert not a and u
    assert all(t.missed for t in tr.tracks.values())


def test_invalid_depth_and_timestamp():
    tr=HandTracker()
    tr.step([d(.3)],1.)
    a,u=tr.step([None],1.03)
    assert not a and u
    a,u=tr.step([d(.3)],1.02)
    assert not a and u


def test_velocity_convergence():
    tr=HandTracker()
    for k in range(30):
        a,_=tr.step([d(.2+.01*k)],1.+k/30.)
    assert a[0].velocity_valid and abs(a[0].velocity[0]-.3)<.05
    assert np.isfinite(a[0].covariance).all()


def test_retire_all_and_no_prediction():
    tr=HandTracker()
    tr.step([d(.3)],1.)
    tr.mark_missing()
    assert all(pred is None for _,_,pred,_ in tr.statuses(1.1,False))
    tr.retire_all()
    assert tr.unresolved_loss and not tr.tracks


def test_long_occlusion_no_long_prediction():
    tr = HandTracker()
    a,_ = tr.step([d(.3,'Left'), d(.6,'Right')], 1.)
    l,r = a[0].id,a[1].id
    tr.step([d(.3,'Left')], 1.1)
    tr.step([d(.3,'Left')], 2.5)
    statuses = {t.id:(state,pred) for t,state,pred,_ in tr.statuses(2.5)}
    assert statuses[r][0] == OCCLUDED and statuses[r][1] is None
    a,u = tr.step([d(.3,'Left'),d(.87,'Right')], 2.6)
    assert a[0].id == l and a[1].id == r and not a[1].velocity_valid and not u


def test_no_birth_on_gate_failure():
    tr = HandTracker()
    a,_ = tr.step([d(.3,'Left'),d(.6,'Right')], 1.)
    a,u = tr.step([d(1.2,'Left'),d(.6,'Right')], 1.05)
    assert 0 not in a and u and set(tr.tracks) == {1,2} and tr.next_id == 3
    a,_ = tr.step([d(.31,'Left'),d(.61,'Right')], 1.1)
    assert a[0].id == 1 and a[1].id == 2


def test_single_track_outlier_does_not_birth():
    tr = HandTracker()
    tr.step([d(.3,'Left')], 1.)
    a,u = tr.step([d(1.2,'Left')], 1.05)
    assert not a and u and tr.next_id == 2
    a,_ = tr.step([d(.31,'Left'),d(.8,'Right')], 1.1)
    assert [a[i].id for i in (0,1)] == [1,2]


def test_expiration_after_identity_timeout():
    tr = HandTracker()
    tr.step([d(.3)], 1.)
    tr.step([], 2.)
    assert 1 in tr.tracks
    tr.step([], 4.1)
    assert not tr.tracks and tr.unresolved_loss
    a,_ = tr.step([d(.3)], 4.2)
    assert a[0].id == 2


if __name__=='__main__':
    tests=[v for k,v in globals().copy().items() if k.startswith('test_')]
    for test in tests:
        test(); print('PASS',test.__name__)
    print(f'{len(tests)} synthetic tests passed')
