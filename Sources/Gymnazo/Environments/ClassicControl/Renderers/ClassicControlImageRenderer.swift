#if canImport(CoreGraphics)
    import CoreGraphics
    import Foundation

    /// `rgb_array` frames for the classic-control environments.
    ///
    /// Sizes, geometry and colors follow Gymnasium's pygame renderers so frames
    /// line up with recordings made from Python.
    enum ClassicControlImageRenderer {
        // MARK: CartPole (600×400)

        static func image(cartPole snapshot: CartPoleSnapshot, poleLength: Float = 0.5) -> CGImage? {
            let width = 600
            let height = 400
            return FrameCanvas.image(width: width, height: height, origin: .bottomLeft) { canvas in
                let worldWidth = CGFloat(snapshot.x_threshold) * 2
                let scale = CGFloat(width) / worldWidth
                let poleWidth: CGFloat = 10
                let poleLen = scale * CGFloat(2 * poleLength)
                let cartWidth: CGFloat = 50
                let cartHeight: CGFloat = 30
                let axleOffset = cartHeight / 4
                let cartX = CGFloat(snapshot.x) * scale + CGFloat(width) / 2
                let cartY: CGFloat = 100

                let l = -cartWidth / 2
                let r = cartWidth / 2
                let t = cartHeight / 2
                let b = -cartHeight / 2
                canvas.fill(
                    polygon: [
                        CGPoint(x: l, y: b), CGPoint(x: l, y: t),
                        CGPoint(x: r, y: t), CGPoint(x: r, y: b),
                    ].map { $0.offset(cartX, cartY) },
                    .black
                )

                let pl = -poleWidth / 2
                let pr = poleWidth / 2
                let pt = poleLen - poleWidth / 2
                let pb = -poleWidth / 2
                let pole = [
                    CGPoint(x: pl, y: pb), CGPoint(x: pl, y: pt),
                    CGPoint(x: pr, y: pt), CGPoint(x: pr, y: pb),
                ].map {
                    $0.rotated(by: -CGFloat(snapshot.theta)).offset(cartX, cartY + axleOffset)
                }
                canvas.fill(polygon: pole, FrameColor(202, 152, 101))
                canvas.fill(
                    circle: CGPoint(x: cartX, y: cartY + axleOffset),
                    radius: poleWidth / 2,
                    FrameColor(129, 132, 203)
                )
                canvas.line(
                    from: CGPoint(x: 0, y: cartY),
                    to: CGPoint(x: CGFloat(width), y: cartY),
                    .black
                )
            }
        }

        // MARK: MountainCar (600×400)

        static func image(mountainCar snapshot: MountainCarSnapshot) -> CGImage? {
            let width = 600
            let height = 400
            return FrameCanvas.image(width: width, height: height, origin: .bottomLeft) { canvas in
                let minPosition = CGFloat(snapshot.minPosition)
                let maxPosition = CGFloat(snapshot.maxPosition)
                let scale = CGFloat(width) / (maxPosition - minPosition)
                let carWidth: CGFloat = 40
                let carHeight: CGFloat = 20
                let clearance: CGFloat = 10
                func curve(_ x: CGFloat) -> CGFloat { sin(3 * x) * 0.45 + 0.55 }

                let track = (0..<100).map { index -> CGPoint in
                    let x = minPosition + (maxPosition - minPosition) * CGFloat(index) / 99
                    return CGPoint(x: (x - minPosition) * scale, y: curve(x) * scale)
                }
                canvas.polyline(track, .black)

                let position = CGFloat(snapshot.position)
                let angle = cos(3 * position)
                let base = CGPoint(
                    x: (position - minPosition) * scale,
                    y: clearance + curve(position) * scale
                )
                let body = [
                    CGPoint(x: -carWidth / 2, y: 0), CGPoint(x: -carWidth / 2, y: carHeight),
                    CGPoint(x: carWidth / 2, y: carHeight), CGPoint(x: carWidth / 2, y: 0),
                ].map { $0.rotated(by: angle).offset(base.x, base.y) }
                canvas.fill(polygon: body, .black)

                for wheel in [CGPoint(x: carWidth / 4, y: 0), CGPoint(x: -carWidth / 4, y: 0)] {
                    let center = wheel.rotated(by: angle).offset(base.x, base.y)
                    canvas.fill(circle: center, radius: carHeight / 2.5, FrameColor(128, 128, 128))
                }

                let goal = CGFloat(snapshot.goalPosition)
                let flagX = (goal - minPosition) * scale
                let flagY1 = curve(goal) * scale
                let flagY2 = flagY1 + 50
                canvas.line(
                    from: CGPoint(x: flagX, y: flagY1),
                    to: CGPoint(x: flagX, y: flagY2),
                    .black
                )
                canvas.fill(
                    polygon: [
                        CGPoint(x: flagX, y: flagY2),
                        CGPoint(x: flagX, y: flagY2 - 10),
                        CGPoint(x: flagX + 25, y: flagY2 - 5),
                    ],
                    FrameColor(204, 204, 0)
                )
            }
        }

        // MARK: Acrobot (500×500)

        static func image(acrobot snapshot: AcrobotSnapshot) -> CGImage? {
            let dimension = 500
            return FrameCanvas.image(
                width: dimension,
                height: dimension,
                origin: .bottomLeft
            ) { canvas in
                let l1 = CGFloat(snapshot.linkLength1)
                let l2 = CGFloat(snapshot.linkLength2)
                let bound = l1 + l2 + 0.2
                let scale = CGFloat(dimension) / (bound * 2)
                let offset = CGFloat(dimension) / 2
                let theta1 = CGFloat(snapshot.theta1)
                let theta2 = CGFloat(snapshot.theta2)

                let p1 = CGPoint(x: -l1 * cos(theta1) * scale, y: l1 * sin(theta1) * scale)
                let p2 = CGPoint(
                    x: p1.x - l2 * cos(theta1 + theta2) * scale,
                    y: p1.y + l2 * sin(theta1 + theta2) * scale
                )
                // Gymnasium swaps each point's coordinates before drawing.
                let joints = [CGPoint.zero, p1, p2].map { CGPoint(x: $0.y, y: $0.x) }
                let thetas = [theta1 - .pi / 2, theta1 + theta2 - .pi / 2]
                let lengths = [l1 * scale, l2 * scale]

                canvas.line(
                    from: CGPoint(x: -2.2 * scale + offset, y: scale + offset),
                    to: CGPoint(x: 2.2 * scale + offset, y: scale + offset),
                    .black
                )
                for index in 0..<2 {
                    let x = joints[index].x + offset
                    let y = joints[index].y + offset
                    let link = [
                        CGPoint(x: 0, y: -0.1 * scale), CGPoint(x: 0, y: 0.1 * scale),
                        CGPoint(x: lengths[index], y: 0.1 * scale),
                        CGPoint(x: lengths[index], y: -0.1 * scale),
                    ].map { $0.rotated(by: thetas[index]).offset(x, y) }
                    canvas.fill(polygon: link, FrameColor(0, 204, 204))
                    canvas.fill(
                        circle: CGPoint(x: x, y: y),
                        radius: (0.1 * scale).rounded(.down),
                        FrameColor(204, 204, 0)
                    )
                }
            }
        }

        // MARK: Pendulum (500×500)

        static func image(pendulum snapshot: PendulumSnapshot, maxTorque: Float = 2) -> CGImage? {
            let dimension = 500
            return FrameCanvas.image(
                width: dimension,
                height: dimension,
                origin: .bottomLeft
            ) { canvas in
                let bound: CGFloat = 2.2
                let scale = CGFloat(dimension) / (bound * 2)
                let offset = CGFloat(dimension / 2)
                let rodLength = scale
                let rodWidth = 0.2 * scale
                let angle = CGFloat(snapshot.theta) + .pi / 2
                let rodColor = FrameColor(204, 77, 77)

                let rod = [
                    CGPoint(x: 0, y: -rodWidth / 2), CGPoint(x: 0, y: rodWidth / 2),
                    CGPoint(x: rodLength, y: rodWidth / 2), CGPoint(x: rodLength, y: -rodWidth / 2),
                ].map { $0.rotated(by: angle).offset(offset, offset) }
                canvas.fill(polygon: rod, rodColor)
                canvas.fill(
                    circle: CGPoint(x: offset, y: offset),
                    radius: (rodWidth / 2).rounded(.down),
                    rodColor
                )
                let rodEnd = CGPoint(x: rodLength, y: 0).rotated(by: angle).offset(offset, offset)
                canvas.fill(circle: rodEnd, radius: (rodWidth / 2).rounded(.down), rodColor)

                // Gymnasium draws a torque arrow sprite here; draw an arc of the same scale.
                if let torque = snapshot.torque, torque != 0 {
                    let magnitude = CGFloat(min(abs(torque) / maxTorque, 1))
                    let radius = scale * 0.5 * max(magnitude, 0.2)
                    let sweep = CGFloat.pi * 1.2
                    let start = CGFloat.pi / 2
                    let clockwise = torque < 0
                    let end = clockwise ? start - sweep : start + sweep
                    canvas.stroke(
                        arcAround: CGPoint(x: offset, y: offset),
                        radius: radius,
                        from: start,
                        to: end,
                        clockwise: clockwise,
                        .black,
                        width: 3
                    )
                    let tip = CGPoint(x: radius * cos(end), y: radius * sin(end))
                        .offset(offset, offset)
                    let tangent = end + (clockwise ? -CGFloat.pi / 2 : CGFloat.pi / 2)
                    let head: CGFloat = 10
                    canvas.fill(
                        polygon: [
                            tip.offset(head * cos(tangent), head * sin(tangent)),
                            tip.offset(head * 0.6 * cos(tangent + 2.2), head * 0.6 * sin(tangent + 2.2)),
                            tip.offset(head * 0.6 * cos(tangent - 2.2), head * 0.6 * sin(tangent - 2.2)),
                        ],
                        .black
                    )
                }

                canvas.fill(
                    circle: CGPoint(x: offset, y: offset),
                    radius: (0.05 * scale).rounded(.down),
                    .black
                )
            }
        }
    }
#endif
