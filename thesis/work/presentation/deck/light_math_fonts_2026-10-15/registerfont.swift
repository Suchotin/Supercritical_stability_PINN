import Foundation
import CoreText
let url = URL(fileURLWithPath: "/Users/suchotin/Library/Fonts/latinmodern-math.otf")
var error: Unmanaged<CFError>?
let ok = CTFontManagerRegisterFontsForURL(url as CFURL, .user, &error)
print("Registered:", ok)
if let e = error { print(e.takeRetainedValue()) }
let font = CTFontCreateWithName("Latin Modern Math" as CFString, 16, nil)
print(CTFontCopyFamilyName(font), CTFontCopyPostScriptName(font))
