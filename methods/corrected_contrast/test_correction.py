import numpy as np
import pytest

from methods.corrected_contrast.correction import Corrected


def test_constant():
    y = np.array([1.,3.,2.])
    c = np.array([[3.,1.,0.],[1.,2.,-.4],[0.,-.4,1.]])
    h = np.array([1.,-2.,1.])
    d = np.ones((3,1))
    r = Corrected(y,c,2*d,d).bound(h)
    np.testing.assert_allclose(r,[2*h@y,0,2*np.sqrt(h@c@h)],atol=2e-14,rtol=0.)


@pytest.mark.parametrize("seed",[13,81,89])
def test_bounds(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(12,16))
    c = x@x.T
    y,h = rng.normal(size=(2,12))
    n = rng.uniform(.65,1.1,(12,4))
    d = rng.uniform(.55,1.2,(12,3))
    obj = Corrected(y,c,n,d)
    upper,offset,sd = obj.bound(h)
    for a,b in [(np.eye(4).repeat(3,0),np.tile(np.eye(3),(4,1))),
                (rng.dirichlet(np.ones(4),2000),rng.dirichlet(np.ones(3),2000))]:
        rows = h*(a@n.T)/(b@d.T)
        assert (rows@y).max() <= upper+1e-12
        assert abs(rows.sum(1)).max() <= offset+1e-12
        assert np.einsum("ij,jk,ik->i",rows,c,rows).max() <= sd**2+1e-12
        for shift in (-3.,3.):
            assert (rows@(y-shift)).max() <= upper+abs(shift)*offset+1e-12


def test_checks():
    x = np.ones((2,1))
    with pytest.raises(ValueError):
        Corrected([0,1],np.eye(2),x,0*x)
    with pytest.raises(ValueError):
        Corrected([0,1],[[1,2],[0,1]],x,x)
    with pytest.raises(ValueError):
        Corrected([0,1],np.eye(2),x,x).bound([1])
