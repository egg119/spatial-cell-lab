# PySide6/Qt LGPL distribution checklist

Development uses PySide6 only through QtCore/QtWidgets and Matplotlib’s Qt canvas. No Qt source code is copied into this repository and no static Qt linking is configured.

Before distributing a Windows commercial build, release engineering must verify the resolved PySide6/Qt licenses, dynamically distribute required Qt DLLs, include the applicable LGPL license text and Qt attribution/source-access information, allow replacement of LGPL libraries, and conduct a formal license audit. Do not use a packaging mode that prevents required library replacement without separate legal review.
