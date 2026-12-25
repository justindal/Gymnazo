#if canImport(CoreGraphics)
    import CoreGraphics
    import Foundation

    extension Poster {
        static let wide = CGSize(width: 600, height: 400)
        static let square = CGSize(width: 400, height: 400)

        // MARK: CartPole

        static func draw(cartPole snapshot: CartPoleSnapshot, on canvas: FrameCanvas) {
            let size = canvas.size
            let dark = FrameColor(hex: 0x3A2408)
            let sand = FrameColor(hex: 0xF2B653)
            let floor: CGFloat = 316
            let scale = size.width / CGFloat(snapshot.x_threshold * 2)
            let x = size.width / 2 + CGFloat(snapshot.x) * scale

            canvas.background(sand)
            canvas.fill(
                CGRect(x: 0, y: floor, width: size.width, height: size.height - floor),
                FrameColor(hex: 0xD9902F))
            canvas.line(
                from: CGPoint(x: 0, y: floor), to: CGPoint(x: size.width, y: floor), dark, width: 3)

            let axle = CGPoint(x: x, y: floor - 38)
            let tip = CGPoint(x: 0, y: -scale).rotated(by: CGFloat(snapshot.theta))
            canvas.line(
                from: axle, to: axle.offset(tip.x, tip.y), FrameColor(hex: 0xFFF4DC), width: 17,
                cap: .round)
            canvas.fill(
                roundedRect: CGRect(x: x - 42, y: floor - 48, width: 84, height: 40), radius: 9,
                dark)
            canvas.fill(circle: axle, radius: 7, sand)
            for offset: CGFloat in [-24, 24] {
                let wheel = CGPoint(x: x + offset, y: floor - 10)
                canvas.fill(circle: wheel, radius: 9, dark)
                canvas.fill(circle: wheel, radius: 3.5, sand)
            }
        }

        // MARK: MountainCar

        static func draw(mountainCar snapshot: MountainCarSnapshot, on canvas: FrameCanvas) {
            let size = canvas.size
            let range = snapshot.maxPosition - snapshot.minPosition
            func ground(_ position: Float) -> CGPoint {
                CGPoint(
                    x: CGFloat((position - snapshot.minPosition) / range) * size.width,
                    y: size.height - 24 - CGFloat(MountainCar.height(at: position))
                        * (size.height - 96)
                )
            }

            canvas.background(FrameColor(hex: 0xB94E32))
            canvas.fill(circle: CGPoint(x: 232, y: 122), radius: 44, skin)
            let track = (0...100).map { ground(snapshot.minPosition + range * Float($0) / 100) }
            canvas.fill(
                polygon: track + [
                    CGPoint(x: size.width, y: size.height), CGPoint(x: 0, y: size.height),
                ],
                FrameColor(hex: 0x6E2A20)
            )
            canvas.polyline(track, FrameColor(hex: 0x8F3D2D), width: 5)
            canvas.flag(at: ground(snapshot.goalPosition), height: 50)

            let before = ground(snapshot.position - 0.01)
            let after = ground(snapshot.position + 0.01)
            let slope = atan2(after.y - before.y, after.x - before.x)
            canvas.placed(at: ground(snapshot.position), angle: slope) {
                canvas.fill(
                    polygon: [
                        CGPoint(x: -15, y: -21), CGPoint(x: -9, y: -33), CGPoint(x: 9, y: -33),
                        CGPoint(x: 17, y: -21),
                    ],
                    FrameColor(hex: 0xBFE3F2)
                )
                canvas.fill(
                    roundedRect: CGRect(x: -25, y: -23, width: 50, height: 16), radius: 6, .white)
                for x: CGFloat in [-14, 14] {
                    canvas.fill(circle: CGPoint(x: x, y: -7), radius: 7.5, ink)
                    canvas.fill(circle: CGPoint(x: x, y: -7), radius: 2.8, .white)
                }
            }
        }

        // MARK: Pendulum

        static func draw(pendulum snapshot: PendulumSnapshot?, on canvas: FrameCanvas) {
            let hub = CGPoint(x: canvas.size.width / 2, y: canvas.size.height / 2)
            let dark = FrameColor(hex: 0x2A1C0A)
            let arm = FrameColor(hex: 0xC0482F)
            canvas.background(FrameColor(hex: 0xE9DCC6))
            canvas.fill(circle: hub, radius: 160, FrameColor(hex: 0xD9C6A5))
            canvas.line(
                from: hub.offset(0, -178), to: hub.offset(0, -166), dark, width: 5, cap: .round)

            let end = CGPoint(x: 0, y: -132).rotated(by: CGFloat(snapshot?.theta ?? .pi))
            let bob = hub.offset(end.x, end.y)
            canvas.line(from: hub, to: bob, arm, width: 24, cap: .round)
            canvas.fill(circle: bob, radius: 25, arm)
            canvas.fill(circle: hub, radius: 14, dark)

            if let torque = snapshot?.torque, abs(torque) > 0.01 {
                // Positive torque raises the angle, which turns the arm clockwise on screen.
                let direction: CGFloat = torque > 0 ? 1 : -1
                let sweep = direction * CGFloat(min(abs(torque) / 2, 1)) * .pi * 0.75
                let radius: CGFloat = 58
                let arc = (0...24).map { step -> CGPoint in
                    let angle = sweep * CGFloat(step) / 24
                    return hub.offset(sin(angle) * radius, -cos(angle) * radius)
                }
                let color = dark.opacity(0.6)
                canvas.polyline(arc, color, width: 6)
                canvas.placed(at: arc[arc.count - 1], angle: sweep) {
                    canvas.fill(
                        polygon: [
                            CGPoint(x: 0, y: -11), CGPoint(x: direction * 15, y: 0),
                            CGPoint(x: 0, y: 11),
                        ],
                        color
                    )
                }
            }
        }

        // MARK: Acrobot

        static let acrobotSize = CGSize(width: 500, height: 500)

        static func draw(acrobot snapshot: AcrobotSnapshot, on canvas: FrameCanvas) {
            let size = canvas.size
            let center = CGPoint(x: size.width / 2, y: size.height / 2)
            let bound = CGFloat(snapshot.linkLength1 + snapshot.linkLength2) + 0.2
            let scale = size.width / (bound * 2)
            func point(_ p: (x: Float, y: Float)) -> CGPoint {
                center.offset(CGFloat(p.x) * scale, -CGFloat(p.y) * scale)
            }
            let dark = FrameColor(hex: 0x0F302E)
            let amber = FrameColor(hex: 0xE9A23B)
            let elbow = point(snapshot.p1)
            let foot = point(snapshot.p2)

            let goal = center.y - CGFloat(snapshot.targetHeight) * scale

            canvas.background(FrameColor(hex: 0x1F5E5B))
            canvas.fill(
                CGRect(x: 0, y: 0, width: size.width, height: goal), FrameColor(hex: 0x2B716C))
            canvas.line(
                from: CGPoint(x: 0, y: goal), to: CGPoint(x: size.width, y: goal),
                FrameColor(hex: 0x8FC1B5), width: 4)
            canvas.line(from: center, to: elbow, FrameColor(hex: 0xF3E3B3), width: 26, cap: .round)
            canvas.line(from: elbow, to: foot, amber, width: 26, cap: .round)
            canvas.fill(circle: foot, radius: 18, amber)
            canvas.fill(circle: center, radius: 9, dark)
            canvas.fill(circle: elbow, radius: 9, dark)
        }

        // MARK: Drone

        static let droneSize = CGSize(width: 500, height: 500)

        static func draw(drone snapshot: DroneSnapshot, on canvas: FrameCanvas) {
            let size = canvas.size
            let half = CGFloat(snapshot.arenaHalfWidth)
            let scale = size.width / (half * 2)
            func point(_ x: Double, _ y: Double) -> CGPoint {
                CGPoint(x: (CGFloat(x) + half) * scale, y: (half - CGFloat(y)) * scale)
            }

            canvas.background(FrameColor(hex: 0xA9CDE0))
            canvas.cloud(at: CGPoint(x: 110, y: 110), scale: 1.3, FrameColor(white: 1, alpha: 0.45))
            canvas.cloud(at: CGPoint(x: 380, y: 190), scale: 1.7, FrameColor(white: 1, alpha: 0.45))
            canvas.fill(
                ellipse: CGPoint(x: 90, y: 500), 210, 62, FrameColor(hex: 0xDFECF4))
            canvas.fill(
                ellipse: CGPoint(x: 410, y: 512), 230, 70, FrameColor(hex: 0xF3F8FB))

            let target = point(snapshot.targetX, snapshot.targetY)
            canvas.fill(circle: target, radius: 22, red.opacity(0.25))
            canvas.fill(circle: target, radius: 9, red)

            let arm = max(30, CGFloat(DroneModel.armLength) * scale)
            let dark = FrameColor(hex: 0x1D3646)
            canvas.placed(at: point(snapshot.x, snapshot.y), angle: -CGFloat(snapshot.angle)) {
                for (x, command) in [(-arm, snapshot.leftCommand), (arm, snapshot.rightCommand)] {
                    let thrust = 14 + 12 * CGFloat(command)
                    for lane: CGFloat in [-9, 0, 9] {
                        canvas.line(
                            from: CGPoint(x: x + lane, y: 11),
                            to: CGPoint(x: x + lane, y: 11 + max(1, thrust - abs(lane) * 0.7)),
                            FrameColor(white: 1, alpha: 0.85), width: 3.5, cap: .round)
                    }
                    canvas.line(
                        from: CGPoint(x: x, y: 0), to: CGPoint(x: x, y: -15), dark, width: 6,
                        cap: .round)
                    canvas.line(
                        from: CGPoint(x: x - 21, y: -15), to: CGPoint(x: x + 21, y: -15),
                        dark.opacity(0.6), width: 5, cap: .round)
                }
                canvas.line(
                    from: CGPoint(x: -arm, y: 0), to: CGPoint(x: arm, y: 0), dark, width: 9,
                    cap: .round)
                canvas.fill(circle: .zero, radius: 15, red)
                canvas.fill(circle: CGPoint(x: 0, y: -2), radius: 5, .white)
            }
        }

        // MARK: LunarLander

        private static let stars: [(center: CGPoint, radius: CGFloat)] = (0..<70).map { index in
            func noise(_ salt: Int) -> CGFloat {
                let value = sin(CGFloat(index * 127 + salt * 311) * 0.731) * 43758.5453
                return value - value.rounded(.down)
            }
            return (CGPoint(x: noise(1) * 600, y: noise(2) * 270), 0.6 + noise(3) * 1.1)
        }
        private static let mountains: [CGPoint] = [
            (0, 400), (0, 270), (60, 238), (120, 262), (190, 214), (250, 246), (330, 204),
            (400, 240),
            (470, 210), (540, 244), (600, 222), (600, 400),
        ].map { CGPoint(x: $0.0, y: $0.1) }

        static func draw(lunarLander snapshot: LunarLanderSnapshot, on canvas: FrameCanvas) {
            let size = canvas.size
            let scale: CGFloat = 30
            func point(_ x: Float, _ y: Float) -> CGPoint {
                CGPoint(x: CGFloat(x) * scale, y: size.height - CGFloat(y) * scale)
            }

            canvas.background(FrameColor(hex: 0x101B42))
            for star in stars {
                canvas.fill(
                    circle: star.center, radius: star.radius, FrameColor(white: 1, alpha: 0.7))
            }
            canvas.fill(
                polygon: mountains, from: FrameColor(hex: 0x5A689C), to: FrameColor(hex: 0x333F70))
            let ground = zip(snapshot.terrainX, snapshot.terrainY).map(point)
            if let first = ground.first, let last = ground.last {
                canvas.fill(
                    polygon: ground + [
                        CGPoint(x: last.x, y: size.height), CGPoint(x: first.x, y: size.height),
                    ],
                    from: FrameColor(hex: 0xC9CBD6), to: FrameColor(hex: 0x6F7593)
                )
            }
            for x in [snapshot.helipadX1, snapshot.helipadX2] {
                canvas.flag(at: point(x, snapshot.helipadY), height: 46)
            }

            let steel = FrameColor(hex: 0xD9D3FA)
            let legs = [
                (point(snapshot.leftLegX, snapshot.leftLegY), snapshot.leftLegAngle),
                (point(snapshot.rightLegX, snapshot.rightLegY), snapshot.rightLegAngle),
            ]
            for (center, angle) in legs {
                canvas.placed(at: center, angle: -CGFloat(angle)) {
                    canvas.line(
                        from: CGPoint(x: 0, y: -8), to: CGPoint(x: 0, y: 7), steel, width: 4,
                        cap: .round)
                    canvas.line(
                        from: CGPoint(x: -5, y: 7), to: CGPoint(x: 5, y: 7), steel, width: 4,
                        cap: .round)
                }
            }
            canvas.placed(at: point(snapshot.x, snapshot.y), angle: -CGFloat(snapshot.angle)) {
                if !snapshot.gameOver {
                    drawExhaust(snapshot, on: canvas)
                }
                drawLander(on: canvas)
            }
        }

        private static func drawExhaust(_ snapshot: LunarLanderSnapshot, on canvas: FrameCanvas) {
            let flame = FrameColor(hex: 0xFFB547)
            let main = CGFloat(min(max(snapshot.mainEnginePower, 0), 1))
            if main > 0 {
                for (width, length, color) in [
                    (CGFloat(8), 26 + 22 * main, flame),
                    (4, 18 + 12 * main, FrameColor(hex: 0xFFF3C4)),
                ] {
                    canvas.fill(
                        polygon: [
                            CGPoint(x: -width, y: 11), CGPoint(x: width, y: 11),
                            CGPoint(x: 0, y: length),
                        ],
                        color
                    )
                }
            }
            let side = CGFloat(min(max(snapshot.sideEnginePower, -1), 1))
            if side != 0 {
                let direction: CGFloat = side > 0 ? -1 : 1
                canvas.fill(
                    polygon: [
                        CGPoint(x: direction * 15, y: -3), CGPoint(x: direction * 15, y: -11),
                        CGPoint(x: direction * (24 + 12 * abs(side)), y: -7),
                    ],
                    flame
                )
            }
        }

        private static func drawLander(on canvas: FrameCanvas) {
            canvas.fill(
                polygon: [
                    CGPoint(x: -13, y: -18), CGPoint(x: 13, y: -18), CGPoint(x: 18, y: 0),
                    CGPoint(x: 18, y: 10), CGPoint(x: -18, y: 10), CGPoint(x: -18, y: 0),
                ],
                from: FrameColor(hex: 0xF4F1FF), to: FrameColor(hex: 0x9A8CE4)
            )
            canvas.fill(
                polygon: [
                    CGPoint(x: -8, y: -12), CGPoint(x: 8, y: -12), CGPoint(x: 10, y: -2),
                    CGPoint(x: -10, y: -2),
                ],
                FrameColor(hex: 0x1A2450)
            )
            canvas.fill(
                roundedRect: CGRect(x: -20, y: 8, width: 40, height: 6), radius: 2,
                FrameColor(hex: 0x5B4FAE))
        }
    }
#endif
