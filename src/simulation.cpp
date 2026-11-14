#include <cmath>
#include <iostream>
#include <random>

#include <Eigen/Eigen>


const double REFERENCE_ATTRACTIVE_FACTOR = 3.6e-28;
const double REFERENCE_REPULSIVE_FACTOR = 1.0e-95;
const double REFERENCE_REPULSIVE_POWER = 8.0;


typedef Eigen::Matrix<double, 1, 3> Point3D;
typedef Eigen::Matrix<double, Eigen::Dynamic, 3> Points3D;


/*
    A is attractiveFactor
    r is distance between atoms
    E_A is attractive potential

    E_A = -A / r

    B is repulsiveFactor
    n is repulsivePower
    r is distance between atoms
    E_B is repulsive potential

    E_B = B / r^n
*/
double calculatePotentialEnergyOfBasicSystem(
    Points3D const &atomPositions,
    double attractiveFactor,
    double repulsiveFactor,
    double repulsivePower
) {
    auto total = 0.0;

    for (auto i = 0; i + 1 < atomPositions.rows(); ++i) {
        auto &a = atomPositions.row(i);
        auto &rest = atomPositions.bottomRows(atomPositions.rows() - (i + 1));
        auto &distances = (rest.rowwise() - a).rowwise().norm();

        auto &attraction = -attractiveFactor / distances.array();
        auto &repulsion = repulsiveFactor / distances.array().pow(repulsivePower);

        total += (attraction + repulsion).sum();
    }

    return total;
}

Points3D _calculateGradientOfPotentialField(
    Points3D const &atomPositions,
    double epsilon,
    double attractiveFactor,
    double repulsiveFactor,
    double repulsivePower,
    double &potential0
) {
    Points3D input(atomPositions);
    Points3D gradient(atomPositions.rows(), atomPositions.cols());

    potential0 = calculatePotentialEnergyOfBasicSystem(atomPositions, attractiveFactor, repulsiveFactor, repulsivePower);

    for (auto r = 0; r < atomPositions.rows(); ++r) {
        for (auto c = 0; c < atomPositions.cols(); ++c) {
            input(r, c) = atomPositions(r, c) + epsilon;

            // this slope calculation kinda sucks, but is more efficient that using a double-sided calculation
            auto potential1 = calculatePotentialEnergyOfBasicSystem(input, attractiveFactor, repulsiveFactor, repulsivePower);
            gradient(r, c) = (potential1 - potential0) / epsilon;

            input(r, c) = atomPositions(r, c);
        }
    }

    return gradient;
}

inline Points3D calculateGradientOfPotentialField(
    Points3D const &atomPositions,
    double epsilon,
    double attractiveFactor,
    double repulsiveFactor,
    double repulsivePower
) {
    double potential0 = 0.0;
    return _calculateGradientOfPotentialField(atomPositions, epsilon, attractiveFactor, repulsiveFactor, repulsivePower, potential0);
}

/*
    Calculates the equilibrium spacing between atoms by finding the location of minimum potential in
    the sum of the atom's attractive and repulsive potential fields.

    A is attractive_factor
    r is distance between atoms
    E_A is attractive potential

    E_A = -A / r

    B is repulsive_factor
    n is repulsive_power
    r is distance between atoms
    E_B is repulsive potential

    E_B = B / r^n
*/
double calculateEquilibriumSpacing(
    double attractiveFactor,
    double repulsiveFactor,
    double repulsivePower
) {
    // XXX Outline the derivation. With E(r) = B / r^n - A / r. Then dE/dr can be found and you end up with this equal to 0 when:
    return std::pow(repulsivePower * repulsiveFactor / attractiveFactor, 1.0 / (repulsivePower - 1.0));
}

Points3D createUniformRandomPoints(Point3D const &extent0, Point3D const &extent1, size_t numberOfAtoms) {
    std::random_device rd;
    std::mt19937 rng(rd());

    std::uniform_real_distribution<double> uniformX(extent0.array()[0], extent1.array()[0]);
    std::uniform_real_distribution<double> uniformY(extent0.array()[1], extent1.array()[1]);
    std::uniform_real_distribution<double> uniformZ(extent0.array()[2], extent1.array()[2]);

    Points3D result(numberOfAtoms, 3);

    for (size_t r = 0; r < numberOfAtoms; ++r) {
        result.row(r) << uniformX(rng), uniformY(rng), uniformZ(rng);
    }

    return result;
}

void optimizeAtomPositions(
    Points3D &atomPositions,
    double epsilon,
    double attractiveFactor,
    double repulsiveFactor,
    double repulsivePower
) {
    double potential0 = 0.0;
    Points3D gradient = _calculateGradientOfPotentialField(atomPositions, epsilon, attractiveFactor, repulsiveFactor, repulsivePower, potential0);

    auto biggest = gradient.maxCoeff();
    auto smallest = gradient.minCoeff();
    if (biggest < 0) {
        biggest = -biggest;
    }
    if (smallest < 0) {
        smallest = -smallest;
    }
    auto factor = std::max(biggest, smallest);
    if (factor == 0) {
        factor = 1;
    }
    gradient /= factor;

    auto step = epsilon / 10.0;

    for (int i = 0; i < 30; ++i) {
        Points3D atomPositionsNext(atomPositions - gradient * step);
        double potential1 = calculatePotentialEnergyOfBasicSystem(atomPositionsNext, attractiveFactor, repulsiveFactor, repulsivePower);

        if (potential1 < potential0) {
            atomPositions = atomPositionsNext;
            potential0 = potential1;
            step *= 1.15;
        } else {
            break;
        }
    }

    step /= 2;

    for (int i = 0; i < 10; ++i) {
        Points3D atomPositionsNext(atomPositions - gradient * step);
        double potential1 = calculatePotentialEnergyOfBasicSystem(atomPositionsNext, attractiveFactor, repulsiveFactor, repulsivePower);

        if (potential1 < potential0) {
            atomPositions = atomPositionsNext;
            potential0 = potential1;
            step /= 2;
        } else {
            break;
        }
    }
}

template <typename T>
void printPoints(Points3D const &atomPositions, T& fout) {
    for (auto r = 0; r < atomPositions.rows(); ++r) {
        for (auto c = 0; c < atomPositions.cols(); ++c) {
            if (c > 0) {
                fout << ',';
            }
            fout << atomPositions(r, c);
        }
        fout << std::endl;
    }
}

void runSample() {
    const double equilibriumSpacing = calculateEquilibriumSpacing(REFERENCE_ATTRACTIVE_FACTOR, REFERENCE_REPULSIVE_FACTOR, REFERENCE_REPULSIVE_POWER);
    const double epsilon = equilibriumSpacing / 1.0e2;
    const size_t numberOfAtoms = 100;

    Point3D extent1(1, 3);
    extent1 << equilibriumSpacing * 3, equilibriumSpacing * 3, equilibriumSpacing * 3;
    Point3D extent0(-extent1);

    Points3D atomPositions(numberOfAtoms, 3);
    atomPositions = createUniformRandomPoints(extent0, extent1, numberOfAtoms);

    calculatePotentialEnergyOfBasicSystem(atomPositions, REFERENCE_ATTRACTIVE_FACTOR, REFERENCE_REPULSIVE_FACTOR, REFERENCE_REPULSIVE_POWER);

    printPoints(atomPositions, std::cout);
    for (auto i = 0; i < 200; ++i) {
        optimizeAtomPositions(atomPositions, epsilon, REFERENCE_ATTRACTIVE_FACTOR, REFERENCE_REPULSIVE_FACTOR, REFERENCE_REPULSIVE_POWER);

        printPoints(atomPositions, std::cout);
        std::cout << std::endl;
    }
}
