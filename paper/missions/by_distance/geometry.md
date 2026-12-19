# Targeted observation by distance: slot counts on the fleet3 test launches (computed from geometry, no scores)

384 launches (seeds 0 to 383; month m has seeds 32(m-1)..32m-1), 8 sites each, 4 open windows per site = 12,288 slots. Distance = great-circle km from a site's centre to the nearest of the four initial balloon positions. Geometry replayed from `balloongym.missions.draw` in NumPy (`distance_geometry.py`; checked equal to v2's source on all 384 launches by `test_by_distance.py`).

| band | sites | share of sites | slots | first-window slots | later-window slots |
|---|---|---|---|---|---|
| [0,50) km | 112 | 3.6% | 448 | 112 | 336 |
| near [50,150) km | 986 | 32.1% | 3,944 | 986 | 2,958 |
| middle [150,250) km | 1,419 | 46.2% | 5,676 | 1,419 | 4,257 |
| far 250+ km | 555 | 18.1% | 2,220 | 555 | 1,665 |

Sites per month, bands in the order above:

| month | inside | near | middle | far |
|---|---|---|---|---|
| 1 | 7 | 73 | 129 | 47 |
| 2 | 8 | 82 | 119 | 47 |
| 3 | 9 | 88 | 124 | 35 |
| 4 | 11 | 77 | 123 | 45 |
| 5 | 11 | 81 | 116 | 48 |
| 6 | 13 | 91 | 107 | 45 |
| 7 | 7 | 88 | 123 | 38 |
| 8 | 10 | 93 | 99 | 54 |
| 9 | 12 | 71 | 118 | 55 |
| 10 | 10 | 89 | 113 | 44 |
| 11 | 4 | 79 | 133 | 40 |
| 12 | 10 | 74 | 115 | 57 |

Distance: min 2.7 km, max 361.2 km, 5/25/50/75/95th percentile [57.7, 125.8, 175.8, 235.0, 304.7] km. Sites within 10 km of an edge (sensitive to edge handling): 50 km: 86, 150 km: 342, 250 km: 257.
