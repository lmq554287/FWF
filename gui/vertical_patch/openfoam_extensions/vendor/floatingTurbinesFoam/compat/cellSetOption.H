// Minimal compatibility layer for the old fvOptions/cellSetOption API.
#ifndef cellSetOptionCompat_H
#define cellSetOptionCompat_H

#include "fvModel.H"
#include "fvMatrices.H"
#include "volFields.H"
#include "wordList.H"
#include "labelList.H"
#include "scalarField.H"
#include "OFstream.H"
#include "OSspecific.H"

namespace Foam
{
namespace fv
{

inline labelList allMeshCells(const fvMesh& mesh)
{
    labelList result(mesh.nCells());
    forAll(result, celli)
    {
        result[celli] = celli;
    }
    return result;
}

inline dictionary optionCoeffs(const dictionary& dict)
{
    for (const word key : {
        "actuatorLineSourceCoeffs",
        "turbineALSourceCoeffs",
        "crossFlowTurbineALSourceCoeffs",
        "axialFlowTurbineALSourceCoeffs"
    })
    {
        if (dict.found(key))
        {
            return dict.subDict(key);
        }
    }
    return dict;
}

} // End namespace fv

} // End namespace Foam

namespace Foam
{
namespace fv
{

using option = fvModel;

class cellSetOption
:
    public fvModel
{
protected:

    const fvMesh& mesh_;
    const word& name_;
    dictionary dict_;
    dictionary coeffs_;
    wordList fieldNames_;
    boolList applied_;
    labelList cells_;
    scalarField V_;

    label fieldIndex(const word& fieldName) const
    {
        forAll(fieldNames_, fieldi)
        {
            if (fieldNames_[fieldi] == fieldName)
            {
                return fieldi;
            }
        }
        return 0;
    }

    virtual void addSup(fvMatrix<vector>&, const label) {}
    virtual void addSup(const volScalarField&, fvMatrix<vector>&, const label) {}
    virtual void addSup(fvMatrix<scalar>&, const label) {}

public:

    cellSetOption
    (
        const word& name,
        const word& modelType,
        const dictionary& dict,
        const fvMesh& mesh
    )
    :
        fvModel(name, modelType, mesh, dict),
        mesh_(mesh),
        name_(this->name()),
        dict_(dict),
        coeffs_(optionCoeffs(dict)),
        fieldNames_(),
        applied_(),
        cells_(allMeshCells(mesh)),
        V_(mesh.V())
    {}

    virtual wordList addSupFields() const
    {
        return fieldNames_;
    }

    virtual bool read(const dictionary& dict)
    {
        if (&dict != &dict_)
        {
            dict_ = dict;
            coeffs_ = optionCoeffs(dict);
        }
        return fvModel::read(dict);
    }

    virtual bool movePoints()
    {
        return true;
    }

    virtual void topoChange(const polyTopoChangeMap&)
    {}

    virtual void mapMesh(const polyMeshMap&)
    {}

    virtual void distribute(const polyDistributionMap&)
    {}

    virtual void addSup
    (
        const volVectorField& U,
        fvMatrix<vector>& eqn
    ) const
    {
        const_cast<cellSetOption*>(this)->addSup
        (
            eqn,
            fieldIndex(U.name())
        );
    }

    virtual void addSup
    (
        const volScalarField& rho,
        const volVectorField& U,
        fvMatrix<vector>& eqn
    ) const
    {
        const_cast<cellSetOption*>(this)->addSup
        (
            rho,
            eqn,
            fieldIndex(U.name())
        );
    }

    virtual void addSup
    (
        const volScalarField& field,
        fvMatrix<scalar>& eqn
    ) const
    {
        const_cast<cellSetOption*>(this)->addSup
        (
            eqn,
            fieldIndex(field.name())
        );
    }
};

} // End namespace fv
} // End namespace Foam

#endif
