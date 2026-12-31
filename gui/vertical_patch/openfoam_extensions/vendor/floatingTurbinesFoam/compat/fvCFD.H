// Compatibility umbrella for turbinesFoam sources written for OpenFOAM v2012.
#ifndef fvCFDCompat_H
#define fvCFDCompat_H

#include "fvModel.H"
#include "fvMatrices.H"
#include "volFields.H"
#include "surfaceFields.H"
#include "fvc.H"
#include "fvm.H"
#include "syncTools.H"
#include "meshTools.H"
#include "OFstream.H"
#include "PtrList.H"
#include "tensor.H"
#include "List.H"

using Foam::label;
using Foam::scalar;
using Foam::vector;
using Foam::tensor;
using Foam::PtrList;

namespace Foam
{
inline List<scalar> degToRad(const List<scalar>& values)
{
    List<scalar> result(values.size());
    forAll(values, i)
    {
        result[i] = Foam::degToRad(values[i]);
    }
    return result;
}
}

#endif
