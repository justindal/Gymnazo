/// Throws ``GymnazoError/invalidConfiguration(_:)`` with `message` unless `isValid`.
func requireSetting(_ isValid: Bool, _ message: @autoclosure () -> String) throws {
    guard isValid else { throw GymnazoError.invalidConfiguration(message()) }
}
