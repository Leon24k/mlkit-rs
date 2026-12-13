//! Derive macros for `mlkit-rs`.
//!
//! `#[derive(ParamSpace)]` on a struct with named fields generates two companions:
//!
//! - `{Name}Grid` — one `Vec<T>` per field; `.build()` returns the full cartesian
//!   product as `Vec<Name>` for `GridSearchCV::param_grid`.
//! - `{Name}Space` — one `Distribution<T>` per field; `.build()` returns a sampler
//!   closure for `RandomizedSearchCV::new`.
//!
//! Generated code refers to `::mlkit::model_selection` by default. Crates that depend
//! on `mlkit-model-selection` directly can override the path with
//! `#[param_space(crate = "mlkit_model_selection")]`.
//!
//! Any field name works except `build`, which is the name of the generated finisher.
//!
//! ```ignore
//! #[derive(Debug, Clone, ParamSpace)]
//! struct Params { n_estimators: usize, learning_rate: f64 }
//!
//! let grid = Params::grid().n_estimators([50, 100]).learning_rate([0.05, 0.1]).build()?;
//! let sampler = Params::space()
//!     .n_estimators(IntUniform::new(20, 200))
//!     .learning_rate(LogUniform::new(1e-3, 0.3))
//!     .build()?;
//! ```

use proc_macro::TokenStream;
use proc_macro2::Span;
use quote::{format_ident, quote};
use syn::ext::IdentExt;
use syn::{Data, DeriveInput, Fields, Ident, LitStr, Path, parse_macro_input};

/// Derive typed hyperparameter grid (`{Name}Grid`) and search space (`{Name}Space`) builders.
#[proc_macro_derive(ParamSpace, attributes(param_space))]
pub fn derive_param_space(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

fn expand(input: &DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
    if !input.generics.params.is_empty() {
        return Err(syn::Error::new_spanned(
            &input.generics,
            "ParamSpace does not support generic structs",
        ));
    }
    let Data::Struct(data) = &input.data else {
        return Err(syn::Error::new_spanned(
            input,
            "ParamSpace can only be derived for structs",
        ));
    };
    let Fields::Named(named) = &data.fields else {
        return Err(syn::Error::new_spanned(
            &data.fields,
            "ParamSpace requires a struct with named fields",
        ));
    };

    let mut krate: Path = syn::parse_quote!(::mlkit::model_selection);
    for attr in &input.attrs {
        if attr.path().is_ident("param_space") {
            attr.parse_nested_meta(|meta| {
                if meta.path.is_ident("crate") {
                    let lit: LitStr = meta.value()?.parse()?;
                    krate = lit.parse()?;
                    Ok(())
                } else {
                    Err(meta.error("expected `crate = \"path\"`"))
                }
            })?;
        }
    }

    let vis = &input.vis;
    let name = &input.ident;
    let grid = format_ident!("{}Grid", name);
    let space = format_ident!("{}Space", name);
    let idents: Vec<_> = named
        .named
        .iter()
        .map(|f| f.ident.clone().unwrap())
        .collect();
    // Each field becomes a setter next to the generated `build()` finisher.
    if let Some(clash) = idents.iter().find(|i| i.unraw() == "build") {
        return Err(syn::Error::new_spanned(
            clash,
            "ParamSpace fields cannot be named `build`: the generated builders already have a `build()` method",
        ));
    }
    let tys: Vec<_> = named.named.iter().map(|f| f.ty.clone()).collect();
    let names: Vec<_> = idents
        .iter()
        .map(|i| LitStr::new(&i.unraw().to_string(), Span::call_site()))
        .collect();
    // Hygienic locals: a user field named `out` or `rng` must not capture them.
    let out = Ident::new("out", Span::mixed_site());
    let rng = Ident::new("rng", Span::mixed_site());
    let grid_doc = format!("Cartesian hyperparameter grid builder for [`{name}`].");
    let space_doc = format!("Randomized hyperparameter search space builder for [`{name}`].");

    // Nested loops for the cartesian product, innermost field varies fastest.
    let mut body =
        quote! { #out.push(#name { #( #idents: ::core::clone::Clone::clone(#idents) ),* }); };
    for ident in idents.iter().rev() {
        body = quote! { for #ident in &self.#ident { #body } };
    }

    Ok(quote! {
        #[doc = #grid_doc]
        #[derive(Debug, Clone, Default)]
        #vis struct #grid {
            #( #idents: ::std::vec::Vec<#tys>, )*
        }

        impl #grid {
            #(
                #[doc = concat!("Candidate values for `", #names, "`.")]
                #[must_use]
                pub fn #idents(mut self, values: impl ::core::iter::IntoIterator<Item = #tys>) -> Self {
                    self.#idents = values.into_iter().collect();
                    self
                }
            )*

            /// Expand into the full cartesian product. Errors if any field has no candidates.
            pub fn build(&self) -> #krate::ParamResult<::std::vec::Vec<#name>> {
                #(
                    if self.#idents.is_empty() {
                        return ::core::result::Result::Err(#krate::param_error(#names, "grid has no candidate values"));
                    }
                )*
                let mut #out = ::std::vec::Vec::new();
                #body
                ::core::result::Result::Ok(#out)
            }
        }

        #[doc = #space_doc]
        #[derive(Default)]
        #vis struct #space {
            #( #idents: ::core::option::Option<::std::boxed::Box<dyn #krate::Distribution<#tys>>>, )*
        }

        impl #space {
            #(
                #[doc = concat!("Sampling distribution for `", #names, "`.")]
                #[must_use]
                pub fn #idents(mut self, dist: impl #krate::Distribution<#tys> + 'static) -> Self {
                    self.#idents = ::core::option::Option::Some(::std::boxed::Box::new(dist));
                    self
                }
            )*

            /// Finish the space, returning a sampler usable by `RandomizedSearchCV::new`.
            /// Errors if any field has no distribution.
            pub fn build(self) -> #krate::ParamResult<impl Fn(&mut #krate::SearchRng) -> #name + Send + Sync> {
                #(
                    let #idents = self.#idents.ok_or_else(|| #krate::param_error(#names, "space has no distribution"))?;
                )*
                ::core::result::Result::Ok(move |#rng: &mut #krate::SearchRng| #name {
                    #( #idents: #krate::Distribution::sample(&*#idents, #rng), )*
                })
            }
        }

        impl #name {
            /// Start a cartesian grid builder for these hyperparameters.
            #vis fn grid() -> #grid {
                <#grid as ::core::default::Default>::default()
            }

            /// Start a randomized search space builder for these hyperparameters.
            #vis fn space() -> #space {
                <#space as ::core::default::Default>::default()
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::expand;

    #[test]
    fn field_named_build_is_rejected_with_a_clear_error() {
        for input in [
            syn::parse_quote!(
                struct P {
                    depth: usize,
                    build: usize,
                }
            ),
            syn::parse_quote!(
                struct P {
                    r#build: usize,
                }
            ),
        ] {
            let err = expand(&input).unwrap_err().to_string();
            assert!(err.contains("cannot be named `build`"), "{err}");
        }
        assert!(
            expand(&syn::parse_quote!(
                struct P {
                    builder: usize,
                }
            ))
            .is_ok()
        );
    }
}
