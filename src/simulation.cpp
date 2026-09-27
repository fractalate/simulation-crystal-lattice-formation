#include <iostream>

#include <Eigen/Eigen>


const double REFERENCE_ATTRACTIVE_FACTOR = 3.6e-28;
const double REFERENCE_REPULSIVE_FACTOR = 1.0e-95;
const double REFERENCE_REPULSIVE_POWER = 8.0;


typedef Eigen::Matrix<double, Eigen::Dynamic, 3> Points3D;


double calculatePotentialEnergyOfBasicSystem(
    Points3D const &atomPositions,
    double attractiveFactor,
    double repulsiveFactor,
    double repulsivePower
) {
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

    auto total = 0.0;

    for (auto i = 0; i + 1 < atomPositions.rows(); ++i) {
        auto &a = atomPositions.row(i);
        auto &rest = atomPositions.bottomRows(atomPositions.rows() - (i + 1));
        auto &distances = (rest.rowwise() - a).rowwise().norm();

        auto &attraction = -attractiveFactor / distances.array();
        auto &repulsion = repulsiveFactor / distances.array().pow(repulsivePower);

        total += (attraction + repulsion).sum();
    }

    std::cout << total << std::endl;

    return total;
}

Points3D calculateGradientOfPotentialField(
    Points3D const &atomPositions,
    double epsilon,
    double attractiveFactor,
    double repulsiveFactor,
    double repulsivePower
) {
    Points3D input(atomPositions);
    Points3D gradient(atomPositions.rows(), atomPositions.cols());

    auto potential0 = calculatePotentialEnergyOfBasicSystem(atomPositions, attractiveFactor, repulsiveFactor, repulsivePower);

    for (auto r = 0; r < atomPositions.rows(); ++r) {
        for (auto c = 0; c < atomPositions.cols(); ++c) {
            input(r, c) = atomPositions(r, c) + epsilon;

            // this slope calculation kinda sucks, but is more efficient that using a double-sided calculation
            auto potential1 = calculatePotentialEnergyOfBasicSystem(input, attractiveFactor, repulsiveFactor, repulsivePower);
            gradient(r, c) = (potential0 - potential1) / epsilon;

            input(r, c) = atomPositions(r, c);
        }
    }

    return gradient;
}

void runSample() {
    Points3D atomPositions(4, 3);

    atomPositions <<
        0.0, 1.0, 2.0,
        3.0, 4.0, 5.0,
        6.0, 7.0, 8.0,
        9.0, 10.0, 11.0
    ;

    calculatePotentialEnergyOfBasicSystem(atomPositions, REFERENCE_ATTRACTIVE_FACTOR, REFERENCE_REPULSIVE_FACTOR, REFERENCE_REPULSIVE_FACTOR);

    Points3D gradient = calculateGradientOfPotentialField(atomPositions, 1.0e-6, REFERENCE_ATTRACTIVE_FACTOR, REFERENCE_REPULSIVE_FACTOR, REFERENCE_REPULSIVE_FACTOR);

    std::cout << gradient << std::endl;
}
