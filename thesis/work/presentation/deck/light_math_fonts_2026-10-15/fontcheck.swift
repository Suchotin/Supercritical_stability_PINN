import Foundation
import CoreText
let families = CTFontManagerCopyAvailableFontFamilyNames() as! [String]
print(families.filter { $0.contains("Math") || $0.contains("Modern") || $0.contains("STIX") }.sorted().joined(separator:"\n"))
for name in ["Latin Modern Math", "STIX Two Math", "Cambria Math"] {
 let font = CTFontCreateWithName(name as CFString, 16, nil)
 print("REQUEST \(name) => \(CTFontCopyFamilyName(font)) / \(CTFontCopyPostScriptName(font))")
}
