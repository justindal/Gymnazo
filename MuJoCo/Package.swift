// swift-tools-version: 6.0

import PackageDescription

let package = Package(
    name: "GymnazoMuJoCo",
    platforms: [
        .macOS(.v15),
        .iOS(.v18),
    ],
    products: [
        .library(name: "GymnazoMuJoCo", targets: ["GymnazoMuJoCo"])
    ],
    dependencies: [
        .package(name: "Gymnazo", path: ".."),
        .package(
            url: "https://github.com/ml-explore/mlx-swift",
            from: "0.33.1"
        ),
    ],
    targets: [
        // Built by Scripts/build-mujoco.sh.
        .binaryTarget(
            name: "mujoco",
            path: "Frameworks/mujoco.xcframework"
        ),
        .target(
            name: "GymnazoMuJoCo",
            dependencies: [
                "mujoco",
                .product(name: "Gymnazo", package: "Gymnazo"),
                .product(name: "MLX", package: "mlx-swift"),
            ],
            resources: [
                .copy("Resources/inverted_pendulum.xml")
            ]
        ),
        .testTarget(
            name: "GymnazoMuJoCoTests",
            dependencies: ["GymnazoMuJoCo"],
            resources: [
                .copy("Fixtures/inverted-pendulum-v5.json")
            ]
        ),
    ]
)
