import sys

from matplotlib import pyplot as plt
from matplotlib import animation


def parse_snapshot(snapshot):
    points = snapshot.split('\n')
    points = [p.split(',') for p in points if p]
    points = [
        tuple(float(x) for x in p)
            for p in points
    ]
    return points


snapshots = sys.stdin.read().split('\n\n')
snapshots = [parse_snapshot(s) for s in snapshots if s]

fig = plt.figure()
ax = fig.add_subplot(projection="3d")

xs, ys, zs = list(zip(*snapshots[0]))
scat = ax.scatter(xs, ys, zs, c="blue")

def animate(i):
    global scat
    global snapshots
    xs, ys, zs = list(zip(*snapshots[i]))
    scat._offsets3d = (xs, ys, zs)
    return (scat,)

ani = animation.FuncAnimation(fig, animate, frames=len(snapshots))

plt.show()

