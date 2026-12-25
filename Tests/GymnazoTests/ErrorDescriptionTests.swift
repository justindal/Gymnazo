import Foundation
import Testing

@testable import Gymnazo

@Suite("Error descriptions")
struct ErrorDescriptionTests {
    @Test
    func descriptionsSayWhatWentWrong() {
        let expected: [(GymnazoError, String)] = [
            (.invalidConfiguration("batchSize must be positive."), "batchSize must be positive."),
            (.stepBeforeReset, "Call reset() before step(_:)."),
            (
                .vectorEnvActionCountMismatch(expected: 4, actual: 2),
                "The vector environment needs 4 actions, one for each environment, got 2."
            ),
            (.actionOutsideSpace(envId: nil), "The action is outside the action space."),
            (
                .actionOutsideSpace(envId: "CartPole"),
                "The action is outside the action space of CartPole."
            ),
        ]
        for (error, description) in expected {
            #expect((error as any Error).localizedDescription == description)
        }
    }

    @Test
    func unknownEnvironmentIsNamed() async {
        do {
            _ = try await Gymnazo.make("NoSuchEnvironment")
            Issue.record("Expected an error.")
        } catch {
            #expect(error.localizedDescription.contains("NoSuchEnvironment"))
        }
    }
}
