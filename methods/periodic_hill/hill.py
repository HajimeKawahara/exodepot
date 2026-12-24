"""Two-axis symmetric, planar periodic trajectories of Hill's equations."""

import numpy as np
from scipy.integrate import solve_bvp, solve_ivp


def orbit(radius, *, retrograde=False, tol=1.e-8):
    """Return a function of polar angle, measured from the stellar axis.

    Units are the Hill radius and inverse orbital frequency. Specify
    the positive y-axis crossing radius. The returned rows are radius,
    radial speed and signed angular speed in the rotating frame.
    """
    if not (0 < radius < 1 and np.isfinite(tol) and 0 < tol < 1):
        raise ValueError("Use a radius and tolerance between zero and one.")
    sign = -1. if retrograde else 1.

    def equations(theta, state):
        r, u, angular_momentum = state
        mean = angular_momentum / r**2
        omega = mean - 1.
        accel = r * (mean**2 + 3. * np.cos(theta)**2 - 1.) - 3. / r**2
        torque = -1.5 * r**2 * np.sin(2. * theta)
        return np.array([u, accel, torque]) / omega

    def crossing(start, end):
        return np.array([start[1], end[1], end[0] - radius])

    theta = np.linspace(0., .5 * np.pi, 33)
    seed = np.array([radius, 0., sign * np.sqrt(3. * radius)])
    result = solve_bvp(equations, crossing, theta, seed[:, None] * np.ones_like(theta),
                       tol=tol, max_nodes=4000)
    r, _, angular_momentum = result.y
    if (not result.success or not np.all(r > 0)
            or not np.all(sign * (angular_momentum / r**2 - 1.) > 0)):
        raise RuntimeError("No regular quarter orbit found.")

    def state(angle):
        angle = np.remainder(angle, np.pi)
        reverse = angle > .5 * np.pi
        r, u, h = result.sol(np.where(reverse, np.pi - angle, angle))
        return np.array([r, np.where(reverse, -u, u), h / r**2 - 1.])

    return state


def stability(state, *, tol=1.e-10):
    """Return period and planar and vertical Floquet traces.

    The planar trace omits the two unit multipliers. Values strictly
    between -2 and 2 indicate oscillatory eigenvalue pairs.
    """
    sign = np.sign(state(0.)[2])

    def variational(angle, y):
        theta = sign * angle
        r, _, w = state(theta)
        c, s = np.cos(theta), np.sin(theta)
        b = 3. / r**3
        xy = 3. * b * s * c
        planar = np.array([[0., 0., 1., 0.], [0., 0., 0., 1.],
                           [3. + b * (3. * c**2 - 1.), xy, 0., 2.],
                           [xy, b * (3. * s**2 - 1.), -2., 0.]])
        vertical = np.array([[0., 1.], [-1. - b, 0.]])
        p = planar @ y[:16].reshape(4, 4)
        v = vertical @ y[16:20].reshape(2, 2)
        return np.concatenate((p.ravel(), v.ravel(), [1.])) * (sign / w)

    initial = np.concatenate((np.eye(4).ravel(), np.eye(2).ravel(), [0.]))
    sol = solve_ivp(variational, (0., 2. * np.pi), initial, method="DOP853",
                    rtol=tol, atol=tol * .01)
    if not sol.success:
        raise RuntimeError(sol.message)
    y = sol.y[:, -1]
    return y[-1], np.trace(y[:16].reshape(4, 4)) - 2., np.trace(y[16:20].reshape(2, 2))
